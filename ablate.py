import os
import sys
import json
import csv
import time
import random
import platform
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import onnx
import onnxruntime as ort

from collections import defaultdict
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model.resnet18 import ResNet18
from model.template import CompactResNet18
from tools.model_config import load_pruned_model_config
from coefficent.coef import SEED, NUM_CLASSES

from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
)


# =========================================================
# 1. 全局配置
# =========================================================

base_dir = os.path.dirname(os.path.abspath(__file__))

png_dir = os.path.join(base_dir, "pngs", "ablate")
log_dir = os.path.join(base_dir, "logs", "ablate")
ptq_sensitivity_dir = os.path.join(
    log_dir,
    "ptq_sensitivity_models",
)

# 仅在目录不存在时创建，不删除现有结果。
os.makedirs(png_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)
os.makedirs(ptq_sensitivity_dir, exist_ok=True)

device = torch.device("cpu")

input_shape = (1, 3, 32, 32)

batch_size = 1
num_workers = 0

warmup_runs = 50
benchmark_runs = 200

noise_stds = (0.05, 0.10, 0.20)

# PTQ 校准样本数量。
ptq_calibration_sizes = (128, 512, 1024, 2048, 4096)

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    ),
])

raw_data_path = os.path.join(
    base_dir,
    "data",
    "raw_data",
)

pretrain_path = os.path.join(
    base_dir,
    "checkpoints",
    "resnet18",
    "best.pth",
)

pruning_config_path = os.path.join(
    base_dir,
    "checkpoints",
    "prune_resnet18",
    "pruning_config.json",
)

finetune_path = os.path.join(
    base_dir,
    "checkpoints",
    "finetune_resnet18",
    "best.pth",
)

qat_config_path = os.path.join(
    base_dir,
    "checkpoints",
    "qat_resnet18",
    "resnet18_qat_config.json",
)

qat_path = os.path.join(
    base_dir,
    "checkpoints",
    "qat_resnet18",
    "resnet18_qat.pth",
)

fp32_onnx_path = os.path.join(
    base_dir,
    "onnx",
    "resnet18_finetuned_fp32.onnx",
)

int8_onnx_path = os.path.join(
    base_dir,
    "onnx",
    "ptq_int8.onnx",
)

# ORT 使用 CPU，避免不同执行设备影响对比。
ort_providers = ["CPUExecutionProvider"]


# =========================================================
# 2. 随机种子与通用工具
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )


def save_csv(rows, path):
    if not rows:
        return

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def get_file_size_mb(path):
    if not os.path.isfile(path):
        return None

    return os.path.getsize(path) / (1024 * 1024)


def load_state_dict(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location="cpu",
        )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]

        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]

    return checkpoint


def get_environment_info():
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "numpy_version": np.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "quantized_engines": list(
            torch.backends.quantized.supported_engines
        ),
        "device": str(device),
        "input_shape": list(input_shape),
        "batch_size": batch_size,
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "seed": SEED,
    }


# =========================================================
# 3. 数据集
# =========================================================

def build_test_loader():
    test_dataset = datasets.CIFAR10(
        root=raw_data_path,
        train=False,
        download=True,
        transform=test_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return test_loader


def build_calibration_loader():
    calibration_dataset = datasets.CIFAR10(
        root=raw_data_path,
        train=True,
        download=True,
        transform=test_transform,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=False,
    )

    return calibration_loader


# =========================================================
# 4. 加载 A、B、C、D、E
# =========================================================

def load_pretrain_model():
    model = ResNet18(
        num_classes=NUM_CLASSES,
    )

    model.load_state_dict(
        load_state_dict(pretrain_path),
        strict=True,
    )

    model = model.cpu().eval()

    return model


def load_finetune_model():
    _, num_classes, hidden_channels_config = (
        load_pruned_model_config(
            pruning_config_path,
        )
    )

    model = CompactResNet18(
        num_classes=num_classes,
        hidden_channels_config=hidden_channels_config,
    )

    model.load_state_dict(
        load_state_dict(finetune_path),
        strict=True,
    )

    model = model.cpu().eval()

    return model, hidden_channels_config


def load_qat_quantized_model(finetune_model):
    with open(
        qat_config_path,
        "r",
        encoding="utf-8",
    ) as file:
        qat_config = json.load(file)

    backend = qat_config["backend"]

    supported_engines = list(
        torch.backends.quantized.supported_engines
    )

    if backend not in supported_engines:
        raise RuntimeError(
            f"QAT backend 不受当前环境支持：{backend}；"
            f"可用后端：{supported_engines}"
        )

    qconfig_mapping = get_default_qat_qconfig_mapping(
        backend,
    )

    qat_model = copy.deepcopy(
        finetune_model,
    ).cpu().train()

    example_inputs = (
        torch.randn(
            *input_shape,
            dtype=torch.float32,
        ),
    )

    qat_model = prepare_qat_fx(
        qat_model,
        qconfig_mapping,
        example_inputs,
    )

    qat_model.eval()

    quantized_model = convert_fx(
        qat_model,
    )

    quantized_model.load_state_dict(
        load_state_dict(qat_path),
        strict=True,
    )

    quantized_model.eval()

    return quantized_model, backend


def load_onnx_model(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    session_options = ort.SessionOptions()

    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        path,
        sess_options=session_options,
        providers=ort_providers,
    )

    if len(session.get_inputs()) != 1:
        raise RuntimeError(
            f"当前脚本要求 ONNX 模型只有一个输入：{path}"
        )

    if len(session.get_outputs()) != 1:
        raise RuntimeError(
            f"当前脚本要求 ONNX 模型只有一个输出：{path}"
        )

    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    if input_info.type != "tensor(float)":
        raise RuntimeError(
            f"ONNX 输入不是 float32：{input_info.type}"
        )

    return {
        "session": session,
        "input_name": input_info.name,
        "output_name": output_info.name,
    }


# =========================================================
# 5. 统一精度评估
# =========================================================

def update_accuracy_counts(
    logits,
    labels,
    class_correct,
    class_total,
):
    if logits.ndim != 2:
        raise RuntimeError(
            f"模型输出维度错误：{tuple(logits.shape)}"
        )

    if logits.shape[1] != NUM_CLASSES:
        raise RuntimeError(
            f"模型输出类别数错误：{logits.shape[1]}"
        )

    predictions = logits.argmax(dim=1)

    top5_indices = logits.topk(
        min(5, NUM_CLASSES),
        dim=1,
    ).indices

    top1_correct = predictions.eq(labels)

    top5_correct = (
        top5_indices.eq(labels.unsqueeze(1))
    ).any(dim=1)

    for class_id in range(NUM_CLASSES):
        mask = labels.eq(class_id)

        class_total[class_id] += mask.sum().item()

        class_correct[class_id] += (
            top1_correct & mask
        ).sum().item()

    return (
        int(labels.size(0)),
        int(top1_correct.sum().item()),
        int(top5_correct.sum().item()),
    )


def finalize_accuracy(
    total,
    top1_correct,
    top5_correct,
    class_correct,
    class_total,
):
    if total == 0:
        raise RuntimeError("没有评估任何样本。")

    class_accuracy = np.divide(
        class_correct,
        class_total,
        out=np.full(
            NUM_CLASSES,
            np.nan,
            dtype=np.float64,
        ),
        where=class_total > 0,
    )

    return {
        "top1_accuracy": top1_correct / total,
        "top5_accuracy": top5_correct / total,
        "class_accuracy": class_accuracy.tolist(),
        "class_correct": class_correct.tolist(),
        "class_total": class_total.tolist(),
        "sample_count": total,
    }


def evaluate_torch_model(model, test_loader):
    model.eval()

    total = 0
    top1_correct = 0
    top5_correct = 0

    class_correct = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    class_total = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.cpu()
            labels = labels.cpu()

            logits = model(images)

            counts = update_accuracy_counts(
                logits,
                labels,
                class_correct,
                class_total,
            )

            total += counts[0]
            top1_correct += counts[1]
            top5_correct += counts[2]

    return finalize_accuracy(
        total,
        top1_correct,
        top5_correct,
        class_correct,
        class_total,
    )


def evaluate_onnx_model(onnx_info, test_loader):
    session = onnx_info["session"]
    input_name = onnx_info["input_name"]
    output_name = onnx_info["output_name"]

    total = 0
    top1_correct = 0
    top5_correct = 0

    class_correct = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    class_total = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    for images, labels in test_loader:
        images_np = images.numpy().astype(
            np.float32,
            copy=False,
        )

        logits_np = session.run(
            [output_name],
            {input_name: images_np},
        )[0]

        logits = torch.from_numpy(
            np.asarray(logits_np),
        )

        counts = update_accuracy_counts(
            logits,
            labels,
            class_correct,
            class_total,
        )

        total += counts[0]
        top1_correct += counts[1]
        top5_correct += counts[2]

    return finalize_accuracy(
        total,
        top1_correct,
        top5_correct,
        class_correct,
        class_total,
    )


# =========================================================
# 6. 推理延迟与 FPS
# =========================================================

def benchmark_torch_model(model):
    model.eval()

    example_input = torch.randn(
        *input_shape,
        dtype=torch.float32,
    )

    times = []

    with torch.inference_mode():
        for _ in range(warmup_runs):
            model(example_input)

        for _ in range(benchmark_runs):
            start = time.perf_counter()

            model(example_input)

            times.append(
                time.perf_counter() - start,
            )

    mean_latency_ms = float(
        np.mean(times) * 1000,
    )

    median_latency_ms = float(
        np.median(times) * 1000,
    )

    return {
        "latency_ms_mean": mean_latency_ms,
        "latency_ms_median": median_latency_ms,
        "fps": 1000.0 / mean_latency_ms,
    }


def benchmark_onnx_model(onnx_info):
    session = onnx_info["session"]
    input_name = onnx_info["input_name"]

    example_input = np.random.default_rng(
        SEED,
    ).standard_normal(
        input_shape,
    ).astype(np.float32)

    for _ in range(warmup_runs):
        session.run(
            None,
            {input_name: example_input},
        )

    times = []

    for _ in range(benchmark_runs):
        start = time.perf_counter()

        session.run(
            None,
            {input_name: example_input},
        )

        times.append(
            time.perf_counter() - start,
        )

    mean_latency_ms = float(
        np.mean(times) * 1000,
    )

    median_latency_ms = float(
        np.median(times) * 1000,
    )

    return {
        "latency_ms_mean": mean_latency_ms,
        "latency_ms_median": median_latency_ms,
        "fps": 1000.0 / mean_latency_ms,
    }


# =========================================================
# 7. Parameters 和 MACs
# =========================================================

def get_module_weight(module):
    weight = getattr(module, "weight", None)

    if callable(weight):
        weight = weight()

    if isinstance(weight, torch.Tensor):
        return weight

    return None


def get_module_bias(module):
    bias = getattr(module, "bias", None)

    if callable(bias):
        bias = bias()

    if isinstance(bias, torch.Tensor):
        return bias

    return None


def count_torch_parameters_and_macs(model):
    params = 0
    macs = 0
    counted_parameter_ids = set()
    hooks = []

    for parameter in model.parameters():
        parameter_id = id(parameter)

        if parameter_id not in counted_parameter_ids:
            params += parameter.numel()
            counted_parameter_ids.add(parameter_id)

    def hook_fn(module, inputs, output):
        nonlocal macs

        if not isinstance(output, torch.Tensor):
            return

        if not inputs:
            return

        input_tensor = inputs[0]

        if not isinstance(input_tensor, torch.Tensor):
            return

        weight = get_module_weight(module)

        if weight is None:
            return

        class_name = module.__class__.__name__

        if "Conv" in class_name and input_tensor.ndim == 4:
            if output.ndim != 4:
                return

            batch_size_actual = output.shape[0]
            out_channels = output.shape[1]
            out_height = output.shape[2]
            out_width = output.shape[3]

            kernel_height = weight.shape[-2]
            kernel_width = weight.shape[-1]

            groups = getattr(module, "groups", 1)

            in_channels_per_group = weight.shape[1]

            macs += (
                batch_size_actual
                * out_channels
                * out_height
                * out_width
                * in_channels_per_group
                * kernel_height
                * kernel_width
            )

        elif "Linear" in class_name and input_tensor.ndim >= 1:
            if output.ndim < 1:
                return

            in_features = weight.shape[-1]
            out_features = weight.shape[0]

            leading_dimensions = int(
                np.prod(output.shape[:-1])
            )

            macs += (
                leading_dimensions
                * in_features
                * out_features
            )

    # 只给卷积和线性层挂钩子。
    for module in model.modules():
        class_name = module.__class__.__name__

        if (
            "Conv" in class_name
            or "Linear" in class_name
        ):
            if get_module_weight(module) is not None:
                hooks.append(
                    module.register_forward_hook(hook_fn)
                )

    example_input = torch.zeros(
        *input_shape,
        dtype=torch.float32,
    )

    model.eval()

    try:
        with torch.inference_mode():
            model(example_input)
    finally:
        for hook in hooks:
            hook.remove()

    return {
        "params": int(params),
        "macs": int(macs),
    }


# =========================================================
# 8. ONNX MACs 与激活内存估算
# =========================================================

def get_onnx_tensor_shapes(model):
    shapes = {}
    element_types = {}

    value_infos = (
        list(model.graph.input)
        + list(model.graph.value_info)
        + list(model.graph.output)
    )

    for value_info in value_infos:
        tensor_type = value_info.type.tensor_type

        if not tensor_type.HasField("shape"):
            continue

        dims = []

        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            else:
                dims.append(None)

        shapes[value_info.name] = dims
        element_types[value_info.name] = tensor_type.elem_type

    return shapes, element_types


def onnx_element_size_bytes(element_type):
    element_sizes = {
        onnx.TensorProto.FLOAT: 4,
        onnx.TensorProto.FLOAT16: 2,
        onnx.TensorProto.DOUBLE: 8,
        onnx.TensorProto.INT8: 1,
        onnx.TensorProto.UINT8: 1,
        onnx.TensorProto.INT16: 2,
        onnx.TensorProto.UINT16: 2,
        onnx.TensorProto.INT32: 4,
        onnx.TensorProto.UINT32: 4,
        onnx.TensorProto.INT64: 8,
        onnx.TensorProto.UINT64: 8,
        onnx.TensorProto.BOOL: 1,
    }

    return element_sizes.get(element_type)


def get_onnx_node_weight_shape(node, initializer_map):
    for input_name in node.input:
        if input_name in initializer_map:
            return tuple(
                initializer_map[input_name].dims
            )

    return None


def analyze_onnx_model(path):
    model = onnx.load(path)

    model = onnx.shape_inference.infer_shapes(
        model,
    )

    shapes, element_types = get_onnx_tensor_shapes(
        model,
    )

    initializer_map = {
        initializer.name: initializer
        for initializer in model.graph.initializer
    }

    initializer_names = set(
        initializer_map.keys()
    )

    # 常量权重不计入激活内存。
    graph_input_names = {
        graph_input.name
        for graph_input in model.graph.input
    }

    graph_output_names = {
        graph_output.name
        for graph_output in model.graph.output
    }

    tensor_bytes = {}

    for name, shape in shapes.items():
        if name in initializer_names:
            continue

        if any(
            dim is None or dim <= 0
            for dim in shape
        ):
            continue

        element_size = onnx_element_size_bytes(
            element_types[name],
        )

        if element_size is None:
            continue

        tensor_bytes[name] = (
            int(np.prod(shape)) * element_size
        )

    max_single_activation_bytes = max(
        (
            size
            for name, size in tensor_bytes.items()
            if name not in graph_input_names
        ),
        default=0,
    )

    # 统计中间张量的最后使用节点。
    last_use = {}

    for node_index, node in enumerate(model.graph.node):
        for input_name in node.input:
            last_use[input_name] = node_index

    # 图输出必须保留到最终输出。
    final_node_index = len(model.graph.node)

    for output_name in graph_output_names:
        last_use[output_name] = final_node_index

    live_bytes = 0
    peak_live_bytes = 0

    live_tensors = set()

    for node_index, node in enumerate(model.graph.node):
        # 先分配当前节点的输出。
        for output_name in node.output:
            if output_name not in tensor_bytes:
                continue

            if output_name in live_tensors:
                continue

            live_tensors.add(output_name)
            live_bytes += tensor_bytes[output_name]

        peak_live_bytes = max(
            peak_live_bytes,
            live_bytes,
        )

        # 释放最后一次使用完毕的输入。
        for input_name in node.input:
            if (
                input_name in live_tensors
                and last_use.get(input_name) == node_index
                and input_name not in graph_output_names
            ):
                live_tensors.remove(input_name)
                live_bytes -= tensor_bytes[input_name]

        peak_live_bytes = max(
            peak_live_bytes,
            live_bytes,
        )

    # 统计常见卷积、矩阵乘法节点。
    macs = 0
    unsupported_nodes = []

    for node in model.graph.node:
        output_name = node.output[0] if node.output else None

        if output_name is None:
            continue

        output_shape = shapes.get(output_name)

        if (
            output_shape is None
            or any(dim is None or dim <= 0 for dim in output_shape)
        ):
            unsupported_nodes.append(node.op_type)
            continue

        if node.op_type in (
            "Conv",
            "QLinearConv",
            "ConvInteger",
        ):
            input_shape = shapes.get(node.input[0])

            weight_shape = None

            if node.op_type == "QLinearConv":
                weight_name = node.input[3]
                if weight_name in initializer_map:
                    weight_shape = tuple(
                        initializer_map[weight_name].dims
                    )
            else:
                weight_shape = get_onnx_node_weight_shape(
                    node,
                    initializer_map,
                )

            if (
                input_shape is None
                or weight_shape is None
                or len(output_shape) != 4
                or len(weight_shape) != 4
            ):
                unsupported_nodes.append(node.op_type)
                continue

            batch = output_shape[0]
            out_channels = output_shape[1]
            out_height = output_shape[2]
            out_width = output_shape[3]

            in_channels_per_group = weight_shape[1]
            kernel_height = weight_shape[2]
            kernel_width = weight_shape[3]

            macs += (
                batch
                * out_channels
                * out_height
                * out_width
                * in_channels_per_group
                * kernel_height
                * kernel_width
            )

        elif node.op_type in (
            "Gemm",
            "MatMul",
            "MatMulInteger",
            "QLinearMatMul",
        ):
            if node.op_type == "QLinearMatMul":
                a_name = node.input[0]
                b_name = node.input[3]
            else:
                a_name = node.input[0]
                b_name = node.input[1]

            a_shape = shapes.get(a_name)

            b_shape = shapes.get(b_name)

            if (
                a_shape is None
                or b_shape is None
                or not a_shape
                or not b_shape
            ):
                unsupported_nodes.append(node.op_type)
                continue

            if node.op_type == "Gemm":
                trans_a = 0
                trans_b = 0

                for attribute in node.attribute:
                    if attribute.name == "transA":
                        trans_a = int(attribute.i)

                    if attribute.name == "transB":
                        trans_b = int(attribute.i)

                if len(a_shape) != 2 or len(b_shape) != 2:
                    unsupported_nodes.append(node.op_type)
                    continue

                reduction_size = (
                    a_shape[0]
                    if trans_a
                    else a_shape[1]
                )

                output_elements = int(
                    np.prod(output_shape)
                )

                macs += output_elements * reduction_size

            else:
                if len(a_shape) < 1 or len(b_shape) < 1:
                    unsupported_nodes.append(node.op_type)
                    continue

                reduction_size = a_shape[-1]

                output_elements = int(
                    np.prod(output_shape)
                )

                macs += output_elements * reduction_size

    return {
        "onnx_file_size_mb": get_file_size_mb(path),
        "params": None,
        "macs": int(macs),
        "max_single_activation_mb": (
            max_single_activation_bytes / (1024 * 1024)
        ),
        "estimated_peak_live_activation_mb": (
            peak_live_bytes / (1024 * 1024)
        ),
        "unsupported_macs_nodes": unsupported_nodes,
    }


# =========================================================
# 9. 统一高斯噪声鲁棒性
# =========================================================

def generate_noise(images, noise_std, rng):
    noise = rng.standard_normal(
        images.shape,
    ).astype(np.float32)

    return (
        images.numpy().astype(np.float32)
        + noise * noise_std
    )


def evaluate_torch_robustness(
    model,
    test_loader,
    noise_std,
):
    model.eval()

    rng = np.random.default_rng(SEED)

    total = 0
    correct = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            noisy_images = generate_noise(
                images,
                noise_std,
                rng,
            )

            noisy_tensor = torch.from_numpy(
                noisy_images,
            )

            logits = model(noisy_tensor)

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return correct / total


def evaluate_onnx_robustness(
    onnx_info,
    test_loader,
    noise_std,
):
    session = onnx_info["session"]
    input_name = onnx_info["input_name"]
    output_name = onnx_info["output_name"]

    rng = np.random.default_rng(SEED)

    total = 0
    correct = 0

    for images, labels in test_loader:
        noisy_images = generate_noise(
            images,
            noise_std,
            rng,
        )

        logits = session.run(
            [output_name],
            {input_name: noisy_images},
        )[0]

        predictions = np.asarray(
            logits,
        ).argmax(axis=1)

        correct += int(
            (predictions == labels.numpy()).sum()
        )

        total += labels.size(0)

    return correct / total


def evaluate_all_robustness(
    model_objects,
    test_loader,
):
    robustness_results = {}

    for model_name, model_object in model_objects.items():
        robustness_results[model_name] = {}

        for noise_std in noise_stds:
            if model_name in (
                "D_fp32_onnx",
                "E_ptq_int8_onnx",
            ):
                accuracy = evaluate_onnx_robustness(
                    model_object,
                    test_loader,
                    noise_std,
                )
            else:
                accuracy = evaluate_torch_robustness(
                    model_object,
                    test_loader,
                    noise_std,
                )

            robustness_results[model_name][
                str(noise_std)
            ] = accuracy

    return robustness_results


# =========================================================
# 10. PTQ 校准敏感性实验
# =========================================================

class CifarCalibrationDataReader(CalibrationDataReader):
    def __init__(
        self,
        calibration_loader,
        input_name,
        max_samples,
    ):
        self.calibration_loader = calibration_loader
        self.input_name = input_name
        self.max_samples = max_samples
        self.iterator = None
        self.sample_count = 0
        self.rewind()

    def rewind(self):
        self.iterator = iter(
            self.calibration_loader,
        )
        self.sample_count = 0

    def get_next(self):
        if self.sample_count >= self.max_samples:
            return None

        try:
            images, _ = next(self.iterator)
        except StopIteration:
            return None

        self.sample_count += images.shape[0]

        return {
            self.input_name: images.numpy().astype(
                np.float32,
                copy=False,
            )
        }


def run_ptq_sensitivity(
    calibration_loader,
    test_loader,
    fp32_input_name,
):
    sensitivity_rows = []

    for calibration_size in ptq_calibration_sizes:
        output_path = os.path.join(
            ptq_sensitivity_dir,
            f"ptq_calibration_{calibration_size}.onnx",
        )

        print(
            f"PTQ 校准敏感性：校准样本数量 = {calibration_size}"
        )

        calibration_reader = CifarCalibrationDataReader(
            calibration_loader,
            fp32_input_name,
            calibration_size,
        )

        quantize_static(
            model_input=fp32_onnx_path,
            model_output=output_path,
            calibration_data_reader=calibration_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            per_channel=True,
        )

        ptq_info = load_onnx_model(
            output_path,
        )

        accuracy = evaluate_onnx_model(
            ptq_info,
            test_loader,
        )

        latency = benchmark_onnx_model(
            ptq_info,
        )

        sensitivity_rows.append({
            "calibration_samples": calibration_size,
            "top1_accuracy": accuracy["top1_accuracy"],
            "top5_accuracy": accuracy["top5_accuracy"],
            "latency_ms_mean": latency["latency_ms_mean"],
            "latency_ms_median": latency["latency_ms_median"],
            "fps": latency["fps"],
            "onnx_file_size_mb": get_file_size_mb(output_path),
            "onnx_path": output_path,
        })

    save_csv(
        sensitivity_rows,
        os.path.join(
            log_dir,
            "ptq_calibration_sensitivity.csv",
        ),
    )

    return sensitivity_rows


# =========================================================
# 11. 图表
# =========================================================

def plot_metric(results, metric_name, filename):
    names = []
    values = []

    for model_name, metrics in results.items():
        value = metrics.get(metric_name)

        if value is None:
            continue

        names.append(model_name)
        values.append(value)

    if not names:
        return

    plt.figure(figsize=(10, 5))
    plt.bar(names, values)
    plt.ylabel(metric_name)
    plt.title(metric_name)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        os.path.join(png_dir, filename),
        dpi=300,
    )

    plt.close()


def plot_class_accuracy(results):
    plt.figure(figsize=(12, 6))

    for model_name, metrics in results.items():
        values = metrics.get("class_accuracy")

        if values is None:
            continue

        plt.plot(
            class_names,
            values,
            marker="o",
            label=model_name,
        )

    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy")
    plt.xticks(rotation=30)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            png_dir,
            "class_accuracy.png",
        ),
        dpi=300,
    )

    plt.close()


def plot_robustness(robustness_results):
    plt.figure(figsize=(10, 6))

    for model_name, values in robustness_results.items():
        x_values = sorted(
            float(key)
            for key in values.keys()
        )

        y_values = [
            values[str(value)]
            for value in x_values
        ]

        plt.plot(
            x_values,
            y_values,
            marker="o",
            label=model_name,
        )

    plt.xlabel("Gaussian Noise Standard Deviation")
    plt.ylabel("Top-1 Accuracy")
    plt.title("Gaussian Noise Robustness")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            png_dir,
            "robustness_comparison.png",
        ),
        dpi=300,
    )

    plt.close()


def plot_ptq_sensitivity(rows):
    if not rows:
        return

    x_values = [
        row["calibration_samples"]
        for row in rows
    ]

    y_values = [
        row["top1_accuracy"]
        for row in rows
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(
        x_values,
        y_values,
        marker="o",
    )

    plt.xlabel("Calibration Samples")
    plt.ylabel("Top-1 Accuracy")
    plt.title("PTQ Calibration Sensitivity")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            png_dir,
            "ptq_calibration_sensitivity.png",
        ),
        dpi=300,
    )

    plt.close()


# =========================================================
# 12. 主程序
# =========================================================

def main():
    set_seed(SEED)

    print("正在加载 CIFAR-10 测试集...")
    test_loader = build_test_loader()

    print("正在加载 CIFAR-10 校准数据...")
    calibration_loader = build_calibration_loader()

    print("正在加载 A 组预训练模型...")
    pretrain_model = load_pretrain_model()

    print("正在加载 B 组微调模型...")
    finetune_model, hidden_channels_config = (
        load_finetune_model()
    )

    print("正在重建 C 组 QAT 量化模型...")
    qat_model, qat_backend = load_qat_quantized_model(
        finetune_model,
    )

    print("正在加载 D 组 FP32 ONNX...")
    fp32_onnx_info = load_onnx_model(
        fp32_onnx_path,
    )

    print("正在加载 E 组 PTQ INT8 ONNX...")
    int8_onnx_info = load_onnx_model(
        int8_onnx_path,
    )

    model_objects = {
        "A_pretrained": pretrain_model,
        "B_finetuned": finetune_model,
        "C_qat_int8": qat_model,
        "D_fp32_onnx": fp32_onnx_info,
        "E_ptq_int8_onnx": int8_onnx_info,
    }

    model_paths = {
        "A_pretrained": pretrain_path,
        "B_finetuned": finetune_path,
        "C_qat_int8": qat_path,
        "D_fp32_onnx": fp32_onnx_path,
        "E_ptq_int8_onnx": int8_onnx_path,
    }

    results = {}

    # -----------------------------------------------------
    # 精度、延迟、文件大小、参数量、MACs
    # -----------------------------------------------------

    for model_name, model_object in model_objects.items():
        print(f"正在评估：{model_name}")

        if model_name in (
            "D_fp32_onnx",
            "E_ptq_int8_onnx",
        ):
            accuracy = evaluate_onnx_model(
                model_object,
                test_loader,
            )

            latency = benchmark_onnx_model(
                model_object,
            )

            static_metrics = analyze_onnx_model(
                model_paths[model_name],
            )

        else:
            accuracy = evaluate_torch_model(
                model_object,
                test_loader,
            )

            latency = benchmark_torch_model(
                model_object,
            )

            static_metrics = count_torch_parameters_and_macs(
                model_object,
            )

        results[model_name] = {
            **accuracy,
            **latency,
            **static_metrics,
            "model_file_size_mb": get_file_size_mb(
                model_paths[model_name],
            ),
        }

    results["C_qat_int8"]["qat_backend"] = qat_backend

    # -----------------------------------------------------
    # ONNX 静态属性
    # -----------------------------------------------------

    for model_name in (
        "D_fp32_onnx",
        "E_ptq_int8_onnx",
    ):
        results[model_name]["onnx_file_size_mb"] = (
            get_file_size_mb(
                model_paths[model_name],
            )
        )

    # -----------------------------------------------------
    # 高斯噪声鲁棒性
    # -----------------------------------------------------

    print("正在进行五组模型的鲁棒性实验...")

    robustness_results = evaluate_all_robustness(
        model_objects,
        test_loader,
    )

    for model_name in results:
        results[model_name]["robustness"] = (
            robustness_results[model_name]
        )

    # -----------------------------------------------------
    # 保存单类别准确率表
    # -----------------------------------------------------

    class_rows = []

    for model_name, metrics in results.items():
        for class_id, class_name in enumerate(class_names):
            class_rows.append({
                "model": model_name,
                "class_id": class_id,
                "class_name": class_name,
                "accuracy": metrics["class_accuracy"][class_id],
                "correct": metrics["class_correct"][class_id],
                "total": metrics["class_total"][class_id],
            })

    save_csv(
        class_rows,
        os.path.join(
            log_dir,
            "class_accuracy.csv",
        ),
    )

    # -----------------------------------------------------
    # 保存鲁棒性表
    # -----------------------------------------------------

    robustness_rows = []

    for model_name, values in robustness_results.items():
        for noise_std, accuracy in values.items():
            robustness_rows.append({
                "model": model_name,
                "noise_std": float(noise_std),
                "top1_accuracy": accuracy,
            })

    save_csv(
        robustness_rows,
        os.path.join(
            log_dir,
            "robustness.csv",
        ),
    )

    # -----------------------------------------------------
    # 保存主指标表
    # -----------------------------------------------------

    summary_rows = []

    for model_name, metrics in results.items():
        summary_rows.append({
            "model": model_name,
            "top1_accuracy": metrics["top1_accuracy"],
            "top5_accuracy": metrics["top5_accuracy"],
            "params": metrics.get("params"),
            "macs": metrics.get("macs"),
            "model_file_size_mb": metrics.get("model_file_size_mb"),
            "onnx_file_size_mb": metrics.get("onnx_file_size_mb"),
            "latency_ms_mean": metrics["latency_ms_mean"],
            "latency_ms_median": metrics["latency_ms_median"],
            "fps": metrics["fps"],
            "max_single_activation_mb": metrics.get(
                "max_single_activation_mb"
            ),
            "estimated_peak_live_activation_mb": metrics.get(
                "estimated_peak_live_activation_mb"
            ),
        })

    save_csv(
        summary_rows,
        os.path.join(
            log_dir,
            "metrics.csv",
        ),
    )

    save_json(
        results,
        os.path.join(
            log_dir,
            "metrics.json",
        ),
    )

    save_json(
        get_environment_info(),
        os.path.join(
            log_dir,
            "environment.json",
        ),
    )

    # -----------------------------------------------------
    # PTQ 校准敏感性实验
    # -----------------------------------------------------

    print("正在进行 PTQ 校准敏感性实验...")

    ptq_sensitivity_rows = run_ptq_sensitivity(
        calibration_loader,
        test_loader,
        fp32_onnx_info["input_name"],
    )

    # -----------------------------------------------------
    # 图表输出
    # -----------------------------------------------------

    plot_metric(
        results,
        "top1_accuracy",
        "top1_accuracy.png",
    )

    plot_metric(
        results,
        "top5_accuracy",
        "top5_accuracy.png",
    )

    plot_metric(
        results,
        "latency_ms_mean",
        "latency_comparison.png",
    )

    plot_metric(
        results,
        "fps",
        "fps_comparison.png",
    )

    plot_metric(
        results,
        "params",
        "params_comparison.png",
    )

    plot_metric(
        results,
        "macs",
        "macs_comparison.png",
    )

    plot_metric(
        results,
        "model_file_size_mb",
        "model_size_comparison.png",
    )

    plot_class_accuracy(results)

    plot_robustness(robustness_results)

    plot_ptq_sensitivity(ptq_sensitivity_rows)

    print("消融实验完成。")
    print(f"图表目录：{png_dir}")
    print(f"数据目录：{log_dir}")
    print(f"PTQ 校准模型目录：{ptq_sensitivity_dir}")


if __name__ == "__main__":
    main()