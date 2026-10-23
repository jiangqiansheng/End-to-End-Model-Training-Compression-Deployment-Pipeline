import torch
import torch.nn as nn
import os
import random
import numpy as np
import copy

from model.resnet18 import ResNet18
from model.template import CompactResNet18
from tools.model_config import load_pruned_model_config
from coefficent.coef import SEED, NUM_CLASSES

import csv
import json
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx
import onnx
import onnxruntime as ort

def prepare_qat_model(float_model, map_config, device):
    qconfig_mapping = map_config
    example_inputs = (torch.randn(1, 3, 32, 32),).cpu() 
    float_model = copy.deepcopy(float_model).cpu()
    float_model.train()
    with torch.no_grad():
        output = float_model(*example_inputs)
    if output.shape != (1, NUM_CLASSES):
        raise RuntimeError(f"Unexpected model output shape: {output.shape}")
    qat_model = prepare_qat_fx(
        float_model,
        qconfig_mapping,
        example_inputs, #必须传入元组
    )
    qat_model = qat_model.to(device)
    return qat_model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备： {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)           # CPU种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)      # 当前GPU
        torch.cuda.manual_seed_all(SEED)  # 多GPU全部
        # 开启确定性算法，保证卷积等运算结果固定
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    #1.五组模型加载
    base_dir = os.path.dirname(os.path.abspath(__file__))
    #预训练模型加载
    pretrain_model = ResNet18(num_classes=NUM_CLASSES).to(device)
    pretrain_path = os.path.join(base_dir, "checkpoints/resnet18/best.pth")
    pretrain_model.load_state_dict(torch.load(pretrain_path, map_location=device))
    pretrain_model.eval()

    #微调后模型加载
    channel_path = os.path.join(base_dir, "checkpoints/prune_resnet18/pruning_config.json")
    (config, num_classes, hidden_channels_config) = load_pruned_model_config(channel_path)
    finetune_model = CompactResNet18(num_classes=num_classes, hidden_channels_config= hidden_channels_config,).to(device)
    finetune_path = os.path.join(base_dir, "checkpoints/finetune_resnet18/best.pth")
    finetune_model.load_state_dict(torch.load(finetune_path, map_location=device))
    finetune_model.eval()

    #QAT量化后模型加载
    qat_config_path = os.path.join(base_dir, "checkpoints/qat_resnet18/resnet18_qat_config.json")
    with open(qat_config_path, "r", encoding="utf-8") as f:
        qat_dict = json.load(f)
    qat_model = prepare_qat_model(finetune_model, qat_dict["qconfig_mapping"], device)
    qat_model.cpu()
    qat_model.eval()
    quantized_model = convert_fx(qat_model)
    quantized_path = os.path.join(base_dir, "checkpoints/qat_resnet18/int8_resnet18_qat.pth")
    quantized_model.load_state_dict(torch.load(pretrain_path, map_location=device))
    quantized_model.eval()

    #fp32 onnx加载
    fp32_raw_path = os.path.join(base_dir, "onnx/resnet18_finetuned_fp32.onnx")
    fp32_onnx = ort.InferenceSession(fp32_raw_path)
    input_fp32_onnx = fp32_onnx.get_inputs()[0].name
    output_fp32_onnx = fp32_onnx.get_outputs()[0].name

    #int8 onnx加载
    int8_onnx_path = os.path.join(base_dir, "onnx/ptq_int8.onnx")
    int8_onnx = ort.InferenceSession(int8_onnx_path)
    input_int8_onnx = int8_onnx.get_inputs()[0].name
    output_int8_onnx = int8_onnx.get_outputs()[0].name

    #测试集加载
    test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
        ])
    raw_data_path = os.path.join(base_dir, "data/raw_data")
    test_dataset = datasets.CIFAR10(root=raw_data_path, train=False, download=True, transform=test_transform)
    calib_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)





