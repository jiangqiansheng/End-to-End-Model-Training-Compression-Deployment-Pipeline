from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED,EPOCH,LR,RESUME_TRAIN
from model.resnet18 import ResNet18
import os
import csv
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader, Subset
from tools.dataset_processor.cifar import cifar_div
from tools import train, val

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备：{device}")

     # 固定random_split划分、随机增强种子
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)           # CPU种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)      # 当前GPU
        torch.cuda.manual_seed_all(SEED)  # 多GPU全部
        # 开启确定性算法，保证卷积等运算结果固定
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    #确定该项目内根目录作为基础路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 使用tools/dataset_processor/cifar.py里的cifar得到训练集和验证集，仅训练集增强
    root = os.path.join(base_dir, "data/raw_data")
    train_ds, val_ds = cifar_div(root, TRAIN_RATIO, SEED)
    len_tds = len(train_ds)
    len_vds = len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    len_tload = len(train_loader)
    len_vload = len(val_loader)

    #模型、损失、优化器
    model = ResNet18(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH)

    #可视初始化
    log_dir = os.path.join(base_dir, "runs/resnet18/train_log")
    writer = SummaryWriter(log_dir)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

# 初始化CSV表头，仅首次创建文件时写入
    fp = os.path.join(base_dir, "logs/resnet18/log.csv")
    os.makedirs(os.path.dirname(fp),exist_ok=True)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    best_val_acc = 0.0
    start_epoch = 0
#判断模型参数文件夹是否存在，无则建立有则不变
    datapath = os.path.join(base_dir, "checkpoints/resnet18/weight.pth")
    os.makedirs(os.path.dirname(datapath),exist_ok=True)
    if RESUME_TRAIN:
        ckpt = torch.load(datapath, map_location=device)
        model.load_state_dict(ckpt["model_laststate"])
        optimizer.load_state_dict(ckpt["opt_state"])
        scheduler.load_state_dict(ckpt["sch_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt["last_acc"]
        print(f"成功加载断点，从epoch{start_epoch+1}开始继续训练，历史最佳acc：{best_val_acc:.4f}")
    else:
        print("无断点可用，从头开始训练")

    #创建png图片保存文件夹
    png_path = os.path.join(base_dir, "pngs")
    os.makedirs(png_path,exist_ok=True)

    #无需l1正则
    mode = None
    lam = 0.0

    epochs = EPOCH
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

        # 保存权重（工业标准方案一）
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/resnet18/best.pth")
        save_dict = {
            "epoch":epoch,
            "model_laststate":model.state_dict(),
            "opt_state":optimizer.state_dict(),
            "sch_state":scheduler.state_dict(),
            "last_acc":val_acc
        }
        torch.save(save_dict, datapath)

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
    print("曲线图已自动保存为 loss_acc_curve.png")





