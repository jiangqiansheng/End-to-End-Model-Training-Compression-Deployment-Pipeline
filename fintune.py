from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED,FINETUNE_EPOCH,LR_FINETUNE,WEIGHT_DECAY,FINETUNE_PATIENCE,RESUME_TRAIN
from model.template import CompactResNet18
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
from tools.resume_tool import save_checkpoint
from tools.model_config import load_pruned_model_config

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
    os.makedirs(finetune_dir, exist_ok=True)
    #创建早停实例检测过拟合和模型精度收敛程度，同时保存best.py和last.py
    stop_acc = earlystop.earlystop(finetune_dir, 0.89, patience = FINETUNE_PATIENCE)

    #创建图片保存文件夹,保存精度损失变化曲线
    png_path = os.path.join(base_dir, "pngs/finetune")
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
    config_path = os.path.join(base_dir, "checkpoints/prune_resnet18/pruning_config.json")

    (config, num_classes, hidden_channels_config) = load_pruned_model_config(config_path)

    model = CompactResNet18(num_classes=num_classes, hidden_channels_config= hidden_channels_config,).to(device)
    weights_path = os.path.join(base_dir, "checkpoints/prune_resnet18/prune_unfintined.pth")
    model.load_state_dict(torch.load(weights_path, map_location=device))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    #设置损失器和优化器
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
    ], lr=LR_FINETUNE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCH)

    #如需断点重训，重新加载起始epoch、最近val_acc和模型、优化器、余弦退火参数
    start_epoch = 0
    if RESUME_TRAIN:
        last_path = os.path.join(finetune_dir, "last.pth")
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", 0.0) # 没有这个key就默认0

        # 如果传入优化器，并且ckpt里面存在优化器状态，才加载
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # scheduler同理
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    #可视初始化
    log_dir = os.path.join(base_dir, "runs/finetune_resnet18/train_log")
    writer = SummaryWriter(log_dir)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

    # 初始化CSV表头，仅首次创建文件时写入
    fp = os.path.join(base_dir, "logs/resnet18/finetune_log.csv")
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
    epochs = FINETUNE_EPOCH
    for epoch in range(start_epoch, epochs):
        #训练阶段
        l1_loss = torch.tensor(0.0, device = device)
        avg_train_loss, train_acc, _ = train.train(model, epoch, device, train_loader, criterion, mode, lam, optimizer, scheduler, len_tload, len_tds)
        # 验证阶段
        avg_val_loss, val_acc = val.val(model, device, val_loader, criterion, len_vload, len_vds)
        scheduler.step()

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

        #每隔5个epoch，保存一遍epoch、val_acc、模型、优化器、余弦退火参数以备断点重训
        if (epoch + 1)/3 == 0:
            save_checkpoint(model, epoch, finetune_dir, best_metric=val_acc)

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
    