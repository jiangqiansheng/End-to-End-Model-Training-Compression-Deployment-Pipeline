import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.resnet18 import ResNet18
import os
from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,LAMBDA_L1,SEED,SPARSE_EPOCH,LR_SPARSE,WEIGHT_DECAY,RESUME_TRAIN,SPARESE_PATIENCE,REL_THESH
import csv
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import random
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tools import train, val, earlystop
from tools.dataset_processor.cifar import cifar_div
from tools.sparse_tool import GammaChecker, collect_bn1, all_gamma
from tools.resume_tool import save_checkpoint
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
    #创建模型参数保存路径"checkpoints/sparse_resnet18"
    sparse_dir = os.path.join(base_dir, "checkpoints/sparse_resnet18")
    os.makedirs(sparse_dir, exist_ok=True)
    #创建早停实例检测过拟合和模型精度收敛程度，同时保存best.py和last.py
    stop_acc = earlystop.earlystop(sparse_dir, 0.89)

    #创建png图片保存文件夹"pngs/sparse_train"
    png_path = os.path.join(base_dir, "pngs/sparse_train")
    os.makedirs(png_path,exist_ok=True)
    #判断gamma稀疏度或50%分位数p50参数稳定性
    stop_gamma = GammaChecker(png_path, SPARSE_EPOCH)


    # 使用tools/dataset_processor/cifar.py里的cifar得到训练集和验证集，仅训练集增强
    root = os.path.join(base_dir, "data/raw_data")
    train_ds, val_ds = cifar_div(root, TRAIN_RATIO, SEED)
    len_tds = len(train_ds)
    len_vds = len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    len_tload = len(train_loader)
    len_vload = len(val_loader)

    model = ResNet18(num_classes=NUM_CLASSES).to(device)
    ckpt_path = os.path.join(base_dir, "checkpoints/resnet18/best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # 稀疏训练仅关闭全部bn层weight_decay,weight_decay较预训练保持不变或轻微增大抑制过拟合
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
    ], lr=LR_SPARSE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SPARSE_EPOCH)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    #如需断点重训，重新加载起始epoch、最近val_acc和模型、优化器、余弦退火参数
    start_epoch = 0
    if RESUME_TRAIN:
        last_path = os.path.join(sparse_dir, "last.pth")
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
    log_dir = os.path.join(base_dir, "runs/sparse_resnet18/sparse_train_log")
    writer = SummaryWriter(log_dir)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

    # 初始化CSV表头1记录稀疏训练精度和损失，仅首次创建文件时写入
    fp = "./logs/resnet18/sparse_log.csv"
    os.makedirs(os.path.dirname(fp),exist_ok=True)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    # 初始化CSV表头2记录bn层gamma参数25%、50%、75%分值变化，仅首次创建文件时写入
    gth = "./logs/resnet18/gamma_log.csv"
    with open(gth, "w", newline="", encoding="utf-8") as g:
            csv_writer = csv.writer(g)
            csv_writer.writerow(["epoch", "p25", "p50", "p75"])

    #判断是否需要对shortcut BN施加L1惩罚及lambda模式：mode=None 无l1；mode="constant" 静态lambda；mode="dynamic" 动态lambda
    mode ="constant"
    lam = LAMBDA_L1
    indicator = None
    if mode == "constant":
        indicator = "p50"
    else:
        indicator = "real_sparsity"
    warm_up = 5
    target_sparsity = 0.3
    gamma_th = 1e-3
    
    epochs = SPARSE_EPOCH
    for epoch in range(start_epoch, epochs):
        #训练阶段
        avg_train_loss, train_acc, lam= train.train(model, epoch, device, train_loader, criterion, mode, lam, optimizer, scheduler, len_tload, len_tds)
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

        #显示当前轮次学习率观察模型收敛程度
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Sparse Epoch:{epoch:2d} | lr:{lr_now:.2e} | ce_loss:{avg_train_loss:.4f}")

        #计算下一轮所需l1_loss和本轮所需sparsity, all_gammas
        bn1_list = collect_bn1(model)
        sparsity, all_gammas = all_gamma(bn1_list,gamma_th= 1e-3)
        # 保存权重，判断模型是否过拟合，精度是否收敛
        stop_acc.update(model, epoch, train_acc, val_acc)

        #每隔5个epoch，保存一遍epoch、val_acc、模型、优化器、余弦退火参数以备断点重训
        if (epoch + 1)/5 == 0:
            save_checkpoint(model, epoch, sparse_dir, best_metric=val_acc)

        #判断模型gamma参数p50分布或稀疏度是否收敛
        stop_gamma.update(epoch, mode, sparsity, all_gammas)
        #判断稀疏训练是否需要早停
        if stop_acc.overfitting:    #检测模型精度是否提前拟合
            break
        if stop_gamma.stable and (not stop_acc.converged):
            print(f"{indicator}已收敛，但验证集精度仍在震荡，建议适当多等待几轮训练至精度稳定，请勿任意增大学习率")
        if stop_acc.converged and (not stop_gamma.stable):
            print(f"验证集准确度已收敛，但{indicator}仍未收敛，建议停止训练，适当增大lambda")
            break
        if stop_gamma.stable and stop_acc.converged:
            print(f"验证集准确度和{indicator}均已收敛，可以早停,观察验证集精度和{indicator}是否达到目标要求")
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
    actual_len = len(train_loss_list)
    ax1.plot(range(1, actual_len+1), train_loss_list, label="train_loss")
    ax1.plot(range(1, actual_len+1), val_loss_list, label="val_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train & Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy曲线
    ax2.plot(range(1, actual_len+1), train_acc_list, label="train_acc")
    ax2.plot(range(1, actual_len+1), val_acc_list, label="val_acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Train & Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    sparse_loss_acc_dir = os.path.join(png_path, "sparse_loss_acc_curve.png")
    plt.savefig(sparse_loss_acc_dir)
    plt.close()
    print("曲线图已自动保存为 sparse_loss_acc_curve.png")
    