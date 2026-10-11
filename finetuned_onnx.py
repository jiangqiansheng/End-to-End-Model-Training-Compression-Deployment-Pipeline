from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED,FINETUNE_EPOCH,LR_FINETUNE,WEIGHT_DECAY,FINETUNE_PATIENCE,RESUME_TRAIN
from model.template import ResNet18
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
from tools.dataset_processor.cifar import cifar_div
from tools import train, val, earlystop
from tools.dataset_processor.cifar import cifar_div
from tools.resume_tool import save_checkpoint
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

if __name__ == "__main__":
    torch.set_num_threads(4)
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
    torch.use_deterministic_algorithms(True)   #强制全部算子走确定性实现

    #确定该项目内根目录作为基础路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    #创建模型参数保存路径"checkpoints/prune_resnet18"保存模型参数
    finetune_dir = os.path.join(base_dir, "checkpoints/finetune_resnet18")

    #模型、损失、优化器设置
    #读取剪枝后模型的通道配置
    channel_path = os.path.join(base_dir, "configs/channel.json")
    with open(channel_path, "r", encoding="utf-8") as f:
        load_ch_cfg = json.load(f)
    model = ResNet18(NUM_CLASSES, load_ch_cfg).to(device)
    data_path = os.path.join(finetune_dir, "best.pth")
    model.load_state_dict(torch.load(data_path, map_location=device))

    # ====================== 导出ONNX（给边缘推理引擎使用） ======================
    model = model.cpu()
    model.eval() #固化全局均值方差、关闭dropout
    dummy_input = torch.randn(1, 3, 32, 32).cpu()  # 和cifar10输入图像尺寸相同
    #创建onnx保存文件夹
    onnx_export_path = os.path.join(base_dir, "onnx/resnet18_finetune_int32.onnx")
    os.makedirs(os.path.dirname(onnx_export_path),exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
        model,
        dummy_input,
        onnx_export_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None
        )
    print(f"ONNX模型导出完成：{onnx_export_path}")

    # ====================== pytorch与onnx精度对比 ======================
    # 构造随机测试输入
    test_img = torch.randn(1,3,32,32).cpu()
    # PyTorch INT8模型推理
    with torch.no_grad():
        pred_pt = model(test_img).numpy()

    # ONNX Runtime加载onnx进行推理
    sess = ort.InferenceSession(onnx_export_path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    pred_onnx = sess.run([output_name], {input_name: test_img.numpy()})[0]

    # 计算最大误差
    max_error = np.max(np.abs(pred_pt - pred_onnx))
    print(f"PyTorch与ONNX输出最大误差：{max_error:.6f}")
