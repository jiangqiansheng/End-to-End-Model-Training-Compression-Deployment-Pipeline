import torch
import os

def save_checkpoint(model, epoch, save_path, best_metric=None, optimizer=None, scheduler=None):
    """
    通用断点保存函数：用于保存 last.pth / best.pth
    :param model: 模型实例（可以是普通浮点模型，也可以是prepare_qat后的带FakeQuant模型）
    :param epoch: 当前轮次
    :param save_path: 保存路径
    :param optimizer: 优化器，可选；None则不保存
    :param scheduler: 学习率调度器，可选；None则不保存
    :param best_metric: 当前最优指标，可选
    """
    last_path = os.path.join(save_path, "last.pth")
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
    }
    # 可选字段：有就保存，没有跳过
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if best_metric is not None:
        ckpt["best_metric"] = best_metric

    torch.save(ckpt, last_path)
    print(f"Checkpoint saved at epoch {epoch} -> {last_path}")

def load_checkpoint(ckpt_path, model, val_acc, optimizer=None, scheduler=None):
    """
    断点加载函数
    返回：(start_epoch, best_metric)
    """
    last_path = os.path.join(ckpt_path, "last.pth")
    ckpt = torch.load(last_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])

    start_epoch = ckpt["epoch"] + 1
    best_metric = ckpt.get("best_metric", 0.0) # 没有这个key就默认0

    # 如果传入优化器，并且ckpt里面存在优化器状态，才加载
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    # scheduler同理
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return start_epoch, best_metric