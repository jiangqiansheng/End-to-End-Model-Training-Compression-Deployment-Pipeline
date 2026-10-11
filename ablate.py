from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED
import os
import csv
import json
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from tools import train, val, earlystop
from tools.resume_tool import save_checkpoint
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
from torchvision import datasets, transforms
from model.template import ResNet18


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("cpu")
    print(f"当前运行设备： {device}")
    #排除随机数影响
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)           # CPU种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)      # 当前GPU
        torch.cuda.manual_seed_all(SEED)  # 多GPU全部
        # 开启确定性算法，保证卷积等运算结果固定
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)   #强制全部算子走确定性实现

    # ===============================  构建校准集===============================
    # 注意：预处理必须和推理时完全一致！非常关键！
    transform_val = transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
    ])
    # 取验证集一部分做校准，不需要标签
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_path = os.path.join(base_dir, "data/raw_data")
    test_dataset = datasets.CIFAR10(root=raw_data_path, train=False, download=True, transform=transform_val)
    # batch_size=1，不要开shuffle！
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    #确定该项目内根目录作为基础路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
   
    # ===================加载剪枝微调后和QAT训练后的32位pytorch模型=======================
    #读取剪枝后模型的通道配置
    channel_path = os.path.join(base_dir, "configs/channel.json")
    with open(channel_path, "r", encoding="utf-8") as f:
        load_ch_cfg = json.load(f)
    
    finetune_path = os.path.join(base_dir, "checkpoints/finetune_resnet18/best.pth")
    py_finetune = ResNet18(NUM_CLASSES, load_ch_cfg).to(device)
    py_finetune.load_state_dict(torch.load(finetune_path, map_location=device))

    qat_path = os.path.join(base_dir, "checkpoints/qat_resnet18/best.pth")
    py_qat = ResNet18(NUM_CLASSES, load_ch_cfg).to(device)
    py_qat.load_state_dict(torch.load(qat_path, map_location=device))

    # ===================加载QAT量化的int8、PTQ量化前fp32和量化后int8的onnx=========
    onnx_dir = os.path.join(base_dir, "onnx")
    qat_path = os.path.join(onnx_dir, "resnet18_qat_int8.onnx")
    ptq_path = os.path.join(onnx_dir, "resnet18_ptq_int8.onnx")
    fp32_path = os.path.join(onnx_dir, "resnet18_finetune_fp32.onnx")

    fp32_onnx = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    qat_onnx = ort.InferenceSession(qat_path, providers=["CPUExecutionProvider"])
    ptq_onnx = ort.InferenceSession(ptq_path, providers=["CPUExecutionProvider"])

    # 初始化计数器
    acc_fp32_torch = 0
    acc_qat_torch = 0
    acc_fp32_onnx = 0
    acc_qat_onnx = 0
    acc_ptq_onnx = 0
    total = 0

    for img_tensor, label in test_loader:
        img_tensor = img_tensor.cpu()
        # ========= PyTorch推理 =========
        with torch.no_grad():
            logits_finetune = py_finetune(img_tensor)
            logits_qat = py_qat(img_tensor)
        pred_fp32_torch = torch.argmax(logits_finetune, dim=1)
        pred_qat_torch = torch.argmax(logits_qat, dim=1)

        # ========= ONNX推理：tensor -> numpy =========
        img_np = img_tensor.numpy()
        input_name_fp32 = fp32_onnx.get_inputs()[0].name
        logits_fp32_onnx = fp32_onnx.run(None, {input_name_fp32: img_np})[0]

        input_name_qat = qat_onnx.get_inputs()[0].name
        logits_qat_onnx = qat_onnx.run(None, {input_name_qat: img_np})[0]

        input_name_ptq = ptq_onnx.get_inputs()[0].name
        logits_ptq_onnx = ptq_onnx.run(None, {input_name_ptq: img_np})[0]

        # ONNX logits转成numpy的预测
        pred_fp32_onnx = np.argmax(logits_fp32_onnx, axis=1)
        pred_qat_onnx = np.argmax(logits_qat_onnx, axis=1)
        pred_ptq_onnx = np.argmax(logits_ptq_onnx, axis=1)

        # 统计正确样本
        acc_fp32_torch += np.sum(pred_fp32_torch.numpy() == label.numpy())
        acc_qat_torch += np.sum(pred_qat_torch.numpy() == label.numpy())
        acc_fp32_onnx += np.sum(pred_fp32_onnx == label.numpy())
        acc_qat_onnx += np.sum(pred_qat_onnx == label.numpy())
        acc_ptq_onnx += np.sum(pred_ptq_onnx == label.numpy())
        total += label.shape[0]

        # 最后计算各模型精度
        acc_fp32_torch /= total
        acc_qat_torch /= total
        acc_fp32_onnx /= total
        acc_qat_onnx /= total
        acc_ptq_onnx /= total


        



