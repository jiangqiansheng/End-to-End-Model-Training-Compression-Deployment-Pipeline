import os
import csv
import json
import random
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import torch_pruning as tp

from coefficent.coef import (
    BATCH_SIZE,
    NUM_CLASSES,
    TRAIN_RATIO,
    SEED,
)

from model.resnet18 import ResNet18
from tools.dataset_processor.cifar import cifar_div
from tools.val import val


# ============================================================
# 1. 设置随机种子，保证复现
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 如果你的环境中某些 TP / CUDA 算子不支持 deterministic，
    # 可以把下面这一行关闭。
    torch.use_deterministic_algorithms(True)


# ============================================================
# 2. 统计模型参数量
# ============================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 3. 统计模型结构
# ============================================================
def get_bn1_channels(model):
    '''获取所有真正参与 Network Slimming 的 BN1 通道数。只统计：
        layer1.0.bn1
        layer1.1.bn1
        layer2.0.bn1
        ...
        layer4.1.bn1
        不统计：stem bn1和Layer的bn2
    '''
    channels = {}
    pruned_layer = {"layer1", "layer2", "layer3", "layer4"}
    for name, module in model.named_modules():
        if not isinstance(module, nn.BatchNorm2d):
            continue
        # 精确匹配layerX.0.bn1和layerX.1.bn1
        parts = name.split(".")
        if (len(parts) == 3 and parts[0] in pruned_layer and parts[1] in {"0", "1"} and parts[2] == "bn1"):
            channels[name] = module.num_features

    return channels


# ============================================================
# 4. 获取完整 BasicBlock 隐藏通道信息
# ============================================================
def get_block_structure(model):
    '''
    保存每一个 BasicBlock 的隐藏通道数量:
    bn1.num_features == conv1.out_channels
                     == conv2.in_channels
    '''
    structure = {}
    pruned_layer = {"layer1", "layer2", "layer3", "layer4"}
    for layer_name in pruned_layer:
        layer = getattr(model, layer_name)
        for block_idx, block in enumerate(layer):
            key = f"{layer_name}.{block_idx}"
            structure[key] = {
                "conv1_in_channels": block.conv1.in_channels,
                "hidden_channels": block.conv1.out_channels,
                "conv2_in_channels": block.conv2.in_channels,
                "conv2_out_channels": block.conv2.out_channels,
                "bn1_channels": block.bn1.num_features,
                "bn2_channels": block.bn2.num_features,
            }
    return structure


# ============================================================
# 5. 计算实际剪枝比例
# ============================================================
def calculate_actual_pruning(before_channels, after_channels):
    result = {}
    for name in before_channels:
        before = before_channels[name]
        after = after_channels[name]
        removed = before - after
        ratio = removed / before if before > 0 else 0.0
        result[name] = {
            "before": before,
            "after": after,
            "removed": removed,
            "actual_prune_ratio": ratio,
        }
    return result


# ============================================================
# 6. 根据 scale 计算目标剪枝率
# ============================================================
def build_pruning_ratios(model, base_prune_rates, scale):
    #实际剪枝率：actual_ratio = base_ratio * scale并限制在 [0, 0.4]
    current_prune_rates = {}
    for layer_name, base_ratio in base_prune_rates.items():
        ratio = base_ratio * scale
        ratio = min(max(ratio, 0.0), 0.4)
        current_prune_rates[layer_name] = ratio
    return current_prune_rates


# ============================================================
# 7. 创建 pruning_ratio_dict
# ============================================================
def build_pruning_ratio_dict(model, current_prune_rates):
    #对每个：layerX.block.bn1 指定该 block 所属 stage 的 pruning ratio。
    prune_dict = {}
    pruned_layer = {"layer1", "layer2", "layer3", "layer4"}
    for layer_name in pruned_layer:
        if layer_name not in current_prune_rates:
            raise ValueError( f"base_prune_rates缺少{layer_name}")
        layer = getattr(model, layer_name)

        for block_idx, block in enumerate(layer):
            bn1 = block.bn1
            prune_dict[bn1] = current_prune_rates[layer_name]
    return prune_dict


# ============================================================
# 8. 检查剪枝结构是否合法
# ============================================================
def check_pruned_model(model):
    #检查：conv1.out_channels、bn1.num_features、conv2.in_channels是否保持一致。
    errors = []
    pruned_layer = {"layer1", "layer2", "layer3", "layer4"}
    for layer_name in pruned_layer:
        layer = getattr(model, layer_name)
        for block_idx, block in enumerate(layer):
            prefix = f"{layer_name}.{block_idx}"
            c1 = block.conv1.out_channels
            bn = block.bn1.num_features
            c2in = block.conv2.in_channels

            if not (c1 == bn == c2in):
                errors.append(
                    f"{prefix}:"
                    f"conv1.out={c1}, "
                    f"bn1={bn}, "
                    f"conv2.in={c2in}"
                )

    if errors:
        raise RuntimeError( "发现非法剪枝结构：\n" + "\n".join(errors))


# ============================================================
# 9. 结构化剪枝
# ============================================================
def prune_model(model,example_input,base_prune_rates,scale,device):
    #每个scale对模型进行一次独立的结构化剪枝
    model = copy.deepcopy(model)
    model = model.to(device)
    # --------------------------------------------------------
    # 获取剪枝前结构
    # --------------------------------------------------------
    before_bn1_channels = get_bn1_channels(model)
    before_structure = get_block_structure(model)
    # --------------------------------------------------------
    # 当前剪枝率
    # --------------------------------------------------------
    current_prune_rates = build_pruning_ratios(model=model,base_prune_rates=base_prune_rates,scale=scale,)
    print("\n当前 scale =", scale)
    print("实际 stage pruning ratio:")
    for layer_name, ratio in current_prune_rates.items():
        print(f"{layer_name}: {ratio:.6f} ({ratio * 100:.3f}%)")
    # --------------------------------------------------------
    # pruning ratio dict
    # --------------------------------------------------------
    prune_dict = build_pruning_ratio_dict(model,current_prune_rates)
    # --------------------------------------------------------
    # Network Slimming 的核心：BNScaleImportance,importance ≈ |gamma|
    # -------------------------------------------------------
    importance = tp.importance.BNScaleImportance(group_reduction="mean",normalizer="mean")
    # --------------------------------------------------------
    # 不剪 classifier
    # --------------------------------------------------------
    ignored_layers = [model.bn1, model.fc]
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        for block in getattr(model, layer_name):
            ignored_layers.append(block.bn2)
    # --------------------------------------------------------
    # 创建结构化剪枝器
    # --------------------------------------------------------
    pruner = tp.pruner.BasePruner(
        model,
        example_inputs=example_input,
        importance=importance,
        root_module_types=(nn.BatchNorm2d,), #必须输入元组
        pruning_ratio= 0.0, #每层默认剪枝率，默认值为50%
        ignored_layers=ignored_layers,
        pruning_ratio_dict=prune_dict,
        global_pruning=False, #采用分层剪枝
        round_to=None         #将剪后通道数量进一步向下取整为输入数据的整数倍（多为4/8），用于硬件部署中优化计算
    )

    # --------------------------------------------------------
    # 执行剪枝
    # --------------------------------------------------------
    pruner.step()
    # --------------------------------------------------------
    # 检查剪枝后的结构
    # --------------------------------------------------------
    check_pruned_model(model)
    # --------------------------------------------------------
    # 获取剪枝后信息
    # --------------------------------------------------------
    after_bn1_channels = get_bn1_channels(model)
    after_structure = get_block_structure(model)
    actual_pruning = calculate_actual_pruning(
        before_bn1_channels,
        after_bn1_channels,
    )
    return (model,current_prune_rates,before_structure,after_structure,actual_pruning)


# ============================================================
# 10. 打印实际剪枝结果
# ============================================================

def print_pruning_result(actual_pruning):

    print("\n========== 实际通道变化 ==========")
    total_before = 0
    total_after = 0

    for name, info in actual_pruning.items():
        before = info["before"]
        after = info["after"]
        removed = info["removed"]
        ratio = info["actual_prune_ratio"]

        total_before += before
        total_after += after
        print(f"{name:20s}:{before:4d} -> {after:4d}, removed={removed:4d}, actual={ratio * 100:7.3f}%")
    total_ratio = ((total_before - total_after) / total_before if total_before > 0 else 0)
    print("----------------------------------")
    print(f"BN1 hidden channels: {total_before} -> {total_after}, ({total_ratio * 100:.3f}% removed)")


# ============================================================
# 11. 统计 MACs / Params
# ============================================================
def get_model_complexity(model, example_input):
    try:
        macs, params = tp.utils.count_ops_and_params(model,example_input)
        return { "macs": int(macs), "params": int(params)}
    except Exception as e:
        print("警告：MACs/Params 统计失败：",repr(e))
        return {"macs": None,"params": count_parameters(model)}


# ============================================================
# 12. 保存 JSON
# ============================================================

def save_json(data, path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=4)


# ============================================================
# 13. 主程序
# ============================================================
if __name__ == "__main__":
    # ========================================================
    # 基础配置
    # ========================================================
    set_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda"if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备：{device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ========================================================
    # 路径
    # ========================================================
    sparse_ckpt_path = os.path.join(base_dir,"checkpoints/sparse_resnet18/best.pth")

    prune_dir = os.path.join(base_dir,"checkpoints/prune_resnet18",)
    os.makedirs(prune_dir,exist_ok=True)
    log_dir = os.path.join(base_dir,"logs/resnet18")
    os.makedirs(log_dir,exist_ok=True)

    # ========================================================
    # 数据
    # ========================================================

    root = os.path.join(base_dir,"data/raw_data")
    _, val_ds = cifar_div(root,TRAIN_RATIO,SEED)
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    len_vds = len(val_ds)
    len_vload = len(val_loader)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ========================================================
    # 加载 sparse model
    # ========================================================

    sparse_model = ResNet18(num_classes=NUM_CLASSES).to(device)
    checkpoint = torch.load(sparse_ckpt_path,map_location=device)
    sparse_model.load_state_dict(checkpoint)
    sparse_model.eval()

    # ========================================================
    # 原始模型参数
    # ========================================================
    origin_params = count_parameters(sparse_model)
    origin_complexity = get_model_complexity(sparse_model,torch.randn(1,3,32,32,device=device))

    _, origin_val_acc = val(
        sparse_model,
        device,
        val_loader,
        criterion,
        len_vload,
        len_vds,
    )

    print("\n====================================")
    print("原始模型")
    print("====================================")
    print(f"Params : {origin_params:,}")
    print(f"MACs: "f"{origin_complexity['macs']}")
    print(f"Val Acc: {origin_val_acc:.6f}")

    # ========================================================
    # 你原来的分层剪枝策略
    # ========================================================
    base_prune_rates = {"layer1": 0.15,"layer2": 0.20,"layer3": 0.25,"layer4": 0.28}
    # ========================================================
    # scale 搜索
    scale_list = [0.07,0.09,0.10,0.12,0.15]

    # ========================================================
    # 精度约束
    # ========================================================
    acc_drop_tol = 0.02
    min_acc = (1.0 - acc_drop_tol) * origin_val_acc
    print("\n精度约束：")
    print(f"origin acc = {origin_val_acc:.6f}")
    print(f"minimum acc = {min_acc:.6f}")

    # ========================================================
    # example input
    # ========================================================
    example_input = torch.randn(1,3,32,32,device=device)
    # ========================================================
    # 保存搜索结果
    # ========================================================
    search_result = []

    # 原模型
    search_result.append({
    "scale": 0.0,
    "val_acc": float(origin_val_acc),
    "accuracy_drop": 0.0,
    "params": int(origin_params),
    "param_reduction": 0.0,
    "macs": origin_complexity["macs"],
    "mac_reduction": 0.0,
    })

    best_result = None

    # ========================================================
    # scale search
    # ========================================================
    for scale in scale_list:
        print("\n\n" + "=" * 70 )
        print(f"开始测试 scale = {scale}")
        print("=" * 70)

        # ----------------------------------------------------
        # 每一次都从同一个 sparse checkpoint 重新复制
        # ----------------------------------------------------
        small_model = copy.deepcopy(sparse_model).to(device)
        # ----------------------------------------------------
        # 剪枝
        # ----------------------------------------------------

        (
            small_model,
            current_prune_rates,
            before_structure,
            after_structure,
            actual_pruning,
        ) = prune_model(
            model=small_model,
            example_input=example_input,
            base_prune_rates=base_prune_rates,
            scale=scale,
            device=device,
        )

        # ----------------------------------------------------
        # 打印实际剪枝
        # ----------------------------------------------------
        print_pruning_result(actual_pruning)
        # ----------------------------------------------------
        # 参数 / MAC
        # ----------------------------------------------------
        pruned_params = count_parameters(small_model )
        pruned_complexity = get_model_complexity(small_model,example_input)
        # ----------------------------------------------------
        # 剪枝后立即验证

        small_model.eval()
        _, pruned_val_acc = val(
            small_model,
            device,
            val_loader,
            criterion,
            len_vload,
            len_vds,
        )

        # ----------------------------------------------------
        # 参数压缩率
        # ----------------------------------------------------

        param_reduction = (1.0- pruned_params / origin_params)

        # ----------------------------------------------------
        # MAC 压缩率
        # ----------------------------------------------------

        if (origin_complexity["macs"] is not None and pruned_complexity["macs"] is not None):
            mac_reduction = (1.0- pruned_complexity["macs"]/ origin_complexity["macs"])
        else:
            mac_reduction = None

        # ----------------------------------------------------
        # 结果
        # ----------------------------------------------------
        result = {
            "scale": float(scale),
            "val_acc": float(pruned_val_acc),
            "accuracy_drop": float(origin_val_acc- pruned_val_acc),
            "params": int(pruned_params),
            "param_reduction": float(param_reduction),
            "macs": pruned_complexity["macs"],
            "mac_reduction": (None if mac_reduction is None else float(mac_reduction)),
            "target_prune_rates":current_prune_rates,
            "actual_pruning":actual_pruning,
            "before_structure":before_structure,
            "after_structure":after_structure,
        }

        search_result.append(result)
        # ----------------------------------------------------
        # 输出
        # ----------------------------------------------------
        print("\n========== 当前结果 ==========")
        print(f"scale: {scale}")
        print(f"Val Acc: {pruned_val_acc:.6f}")
        print(f"Accuracy Drop: {origin_val_acc - pruned_val_acc:.6f}")
        print(f"Params: {pruned_params:,}")
        print(f"Param Reduction: {param_reduction * 100:.3f}%")
        print(f"MACs: {pruned_complexity['macs']}")

        if mac_reduction is not None:
            print(f"MAC Reduction: {mac_reduction * 100:.3f}%" )

        # ----------------------------------------------------
        # 判断是否满足精度约束
        # ----------------------------------------------------
        feasible = ( pruned_val_acc >= min_acc)
        print(f"Accuracy Constraint: {'PASS' if feasible else 'FAIL'}")

        # ----------------------------------------------------
        # 保存当前最优,这里不是按准确率最大,而是在满足精度约束的情况下，选择 scale 最大的模型。
        # ----------------------------------------------------
        if feasible:
            if (best_result is None or scale > best_result["scale"]):
                best_result = result

    # ========================================================
    # 保存 CSV
    # ========================================================
    csv_path = os.path.join(log_dir,"prune_search.csv")

    with open(csv_path,"w",newline="",encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scale",
            "val_acc",
            "accuracy_drop",
            "params",
            "param_reduction",
            "macs",
            "mac_reduction",
        ])

        for result in search_result:
            writer.writerow([
                result["scale"],
                result["val_acc"],
                result["accuracy_drop"],
                result["params"],
                result["param_reduction"],
                result["macs"],
                result["mac_reduction"],
            ])

    print(f"\n搜索结果已保存：{csv_path}")

    # ========================================================
    # 没有满足条件
    # ========================================================

    if best_result is None:
        raise RuntimeError(
            "\n没有任何 scale 满足精度约束。\n"
            "请检查：\n"
            "1. sparse training 是否正确\n"
            "2. BN gamma 是否真的稀疏\n"
            "3. pruning importance 是否正确\n"
            "4. scale 范围是否合理\n"
           "5. 是否应该在 fine-tuning 后再判断最终精度"
        )

    # ========================================================
    # 重新生成最终最佳模型
    # ========================================================
    best_scale = best_result["scale"]
    print("\n\n"+ "=" * 70)
    print(f"最终选择 scale = {best_scale}")
    print("=" * 70)

    final_model = copy.deepcopy(sparse_model).to(device)

    (
        final_model,
        final_prune_rates,
        final_before_structure,
        final_after_structure,
        final_actual_pruning,
    ) = prune_model(
        model=final_model,
        example_input=example_input,
        base_prune_rates=base_prune_rates,
        scale=best_scale,
        device=device,
    )

    # ========================================================
    # 最终 sanity check
    # ========================================================

    check_pruned_model(final_model)
    final_model.eval()
    _, final_val_acc = val(
        final_model,
        device,
        val_loader,
        criterion,
        len_vload,
        len_vds,
    )

    final_params = count_parameters(final_model)
    final_complexity = get_model_complexity(final_model,example_input)

    # ========================================================
    # 最终模型文件
    # ========================================================
    weights_path = os.path.join(prune_dir,"pruned_unfinetuned.pth")
    torch.save(final_model.state_dict(),weights_path)
    # ========================================================
    # pruning config
    # ========================================================
    config = {

        "model": {"name": "ResNet18", "num_classes": NUM_CLASSES,"input_shape": [1,3,32,32,]},
        "torch": {"torch_version":torch.__version__,"torch_pruning_version":tp.__version__},
        "source": {"checkpoint":sparse_ckpt_path},
        "pruning": {"method":"Network Slimming", "importance":"BNScaleImportance","global_pruning":False,"scale":best_scale,"base_prune_rates":base_prune_rates,
            "actual_target_prune_rates":final_prune_rates,"actual_pruning":final_actual_pruning},
        "architecture": {"before":final_before_structure,"after":final_after_structure},
        "metrics": {"origin_val_acc":float(origin_val_acc), "pruned_val_acc":float(final_val_acc),
           "accuracy_drop":float(origin_val_acc- final_val_acc),
            "origin_params":int(origin_params),
            "pruned_params":int(final_params),
           "param_reduction":float(1.0 - final_params/ origin_params),
            "origin_macs":origin_complexity["macs"],
           "pruned_macs":final_complexity["macs"],
            "mac_reduction":
                (
                    None
                    if ( origin_complexity["macs"] is None or final_complexity["macs"] is None)
                    else float(1.0- final_complexity["macs"]/ origin_complexity["macs"])
                )
        },
    }

    config_path = os.path.join(prune_dir,"pruning_config.json")
    save_json(config,config_path)
    # ========================================================
    # 输出最终结果
    # ========================================================

    print("\n\n"+ "=" * 70)
    print("最终剪枝模型")
    print("=" * 70)
    print(f"Best scale: {best_scale}")
    print(f"Val Acc: {final_val_acc:.6f}")
    print(f"Params: " f"{final_params:,}")
    print(f"Param Reduction: "f"{(1 - final_params / origin_params) * 100:.3f}%")
    print(f"MACs: {final_complexity['macs']}")
    if (origin_complexity["macs"] is not None and final_complexity["macs"] is not None):
        print(f"MAC Reduction: {(1 - final_complexity['macs'] / origin_complexity['macs']) * 100:.3f}%")
    print(f"\n权重保存：{weights_path}")
    print(f"配置保存：{config_path}")