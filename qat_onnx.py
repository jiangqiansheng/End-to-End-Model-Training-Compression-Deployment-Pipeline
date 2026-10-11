from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED,QAT_EPOCH,LR_QAT,WEIGHT_DECAY,QAT_PATIENCE,QAT_WARNING,QAT_OVERFITTING
from model.template import CompactResNet18
from model.qat import QuantResNet18
import os
import csv
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from torch.utils.data import random_split, DataLoader
from tools.dataset_processor.cifar import cifar_div
from tools import train, val, earlystop
import torch.ao.quantization as quantization
import onnxruntime as ort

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
    #创建模型参数保存路径"checkpoints/qat_resnet18"保存模型参数
    qat_dir = os.path.join(base_dir, "checkpoints/qat_resnet18")
    os.makedirs(qat_dir, exist_ok=True)
    #创建早停实例检测过拟合和模型精度收敛程度，同时保存best.py和last.py
    stop_acc = earlystop.earlystop(qat_dir, 0.89, warning_gap = QAT_WARNING, overfit_gap =QAT_OVERFITTING, patience = QAT_PATIENCE)

    #创建图片保存文件夹,保存精度损失变化曲线
    png_path = os.path.join(base_dir, "pngs/qat")
    os.makedirs(png_path,exist_ok=True)

    # 使用tools/dataset_processor/cifar.py里的cifar得到训练集和验证集，仅训练集增强
    root = os.path.join(base_dir, "data/raw_data")
    train_ds, val_ds = cifar_div(root, TRAIN_RATIO, SEED)
    len_tds = len(train_ds)
    len_vds = len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    len_tload = len(train_loader)
    len_vload = len(val_loader)

    #模型、损失、优化器设置
    #读取剪枝后模型的通道配置

    # 加载通道配置，构建模型resnet18
    channel_path = os.path.join(base_dir, "configs/channel.json")
    with open(channel_path, "r", encoding="utf-8") as f:
        load_ch_cfg = json.load(f)
    ori_model = CompactResNet18(NUM_CLASSES, load_ch_cfg, weights = None).to(device)
    #对输入施加伪量化，对输出解除伪量化
    model = QuantResNet18(ori_model, num_classes=NUM_CLASSES)
    #加载微调后模型参数
    data_path = os.path.join(base_dir, "checkpoints/finetune_resnet18/best.pth")
    model.load_state_dict(torch.load(data_path, map_location=device))

    # -------------------------- 3. QAT 配置 & Prepare模型 --------------------------
    # QConfig：权重按通道量化，激活按张量量化
    qconfig = quantization.QConfig(
    activation=quantization.default_fake_quant,
    weight=quantization.default_per_channel_weight_fake_quant
    )
    model.qconfig = qconfig

    # 准备模型：插入FakeQuant伪量化层；prepare必须在CPU执行
    model.train() #开启observer和伪量化计算，不断更新scale和zero_point同时进行量化——反量化
    model.cpu()
    quantization.prepare_qat(model, inplace=True)
    model.to(device)

    #设置损失器和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # 微调阶段仍关闭全部bn层weight_decay,weight_decay较预训练保持不变或轻微增大抑制过拟合
    decay_params = []
    no_decay_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".bn" in n:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = optim.AdamW([
        {"params": decay_params, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0}
    ], lr=LR_QAT)
    scheduler = None #qat阶段模型已非常敏感，余弦退火反而会加剧震荡

    #epoch在6~10之间，重训代价小，无需断点续训

    #可视初始化
    log_dir = os.path.join(base_dir, "runs/qat_resnet18/train_log")
    writer = SummaryWriter(log_dir)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

    # 初始化CSV表头，仅首次创建文件时写入
    fp = os.path.join(base_dir, "logs/resnet18/qat_log.csv")
    os.makedirs(os.path.dirname(fp),exist_ok=True)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    best_val_acc = 0.0
    start_epoch = 0
    
    #无需l1正则
    mode = None
    lam = 0.0

    #开始微调
    epochs = QAT_EPOCH
    for epoch in range(start_epoch, epochs):
        #训练阶段
        l1_loss = torch.tensor(0.0, device = device)
        avg_train_loss, train_acc, _ = train.train(model, epoch, device, train_loader, criterion, mode, lam, optimizer, scheduler, len_tload, len_tds)
        #后期冻结观测器，稳定量化参数
        if epoch >= 5:
            model.apply(quantization.disable_observer)
        # 验证阶段
        avg_val_loss, val_acc = val.val(model, device, val_loader, criterion, len_vload, len_vds)

        # 保存数据
        train_loss_list.append(avg_train_loss)
        val_loss_list.append(avg_val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        # Tensorboard写入
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        writer.add_scalar("Acc/Train", train_acc, epoch)
        writer.add_scalar("Acc/Val", val_acc, epoch)

        # 追加写入CSV
        with open(fp, "a", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([epoch+1, avg_train_loss, avg_val_loss, train_acc, val_acc])

        print(f"Epoch:{epoch+1} | TrainLoss:{avg_train_loss:.4f} | ValLoss:{avg_val_loss:.4f} | TrainAcc:{train_acc:.4f} | ValAcc:{val_acc:.4f}")

        # 保存权重，判断模型是否过拟合
        stop_acc.update(model, epoch, train_acc, val_acc)

        #epoch太小，重训代价小，无需保存中间数据

        if stop_acc.overfitting:    
                break
        #判断模型精度是否收敛
        if stop_acc.converged:
            print(f"验证集精度度已收敛，可以早停")
            break
        print("  ")

    writer.close()

    #训练结束自动绘制并保存高清图片 
    # 配置高清参数
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    except ValueError:
        print("警告：当前环境无SimHei黑体，Matplotlib中文可能乱码")

    # 绘制双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Loss曲线
    ax1.plot(range(1, epochs+1), train_loss_list, label="train_loss")
    ax1.plot(range(1, epochs+1), val_loss_list, label="val_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train & Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy曲线
    ax2.plot(range(1, epochs+1), train_acc_list, label="train_acc")
    ax2.plot(range(1, epochs+1), val_acc_list, label="val_acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Train & Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    loss_acc_path = os.path.join(png_path, "loss_acc_curve.png")
    plt.savefig(loss_acc_path)
    plt.close()
    print(f"曲线图已自动保存在{loss_acc_path}")

    #对模型真int8量化，保存量化后参数
    model.cpu()
    model.eval()
    quantization.convert(model, inplace=True) #真正量化，融合conv和bn层，convert后模型只能在cpu训练
    # 保存量化模型
    int8_qat = os.path.join(qat_dir, "int8_resnet18_qat.pth")
    torch.save(model.state_dict(), int8_qat)
    print(f"QAT完成，已导出INT8量化模型参数到{int8_qat}")

    #检测conv和bn层是否融合成功
    # convert之后打印模型模块，看还有没有BatchNorm2d
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            print(f"️ BN没有被融合：{name}")

    # ====================== 导出ONNX（给边缘推理引擎使用） ======================
    dummy_input = torch.randn(1, 3, 32, 32)  # 和cifar10输入图像尺寸相同
    #创建onnx保存文件夹
    onnx_export_path = os.path.join(base_dir, "onnx/resnet18_qat_int8.onnx")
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