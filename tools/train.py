import torch
from tools.sparse_tool import l1_penalty
from coefficent.coef import LAMBDA_L1

#调用验证函数进行验证集损失计算和梯度更新，输出验证集平均精度和损失
def train(model, epoch, device, train_loader, criterion, mode, lam, optimizer, scheduler, len1, len2):
    model.train()
    ce_loss_sum = 0.0
    correct_train = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        pred = model(imgs)
        ce_loss = criterion(pred, labels)
        #无需slimming——BN
        if mode == None:
            total_loss = ce_loss * imgs.size(0)
        #稀疏训练情形，需要slimming——BN对每个layer的BN1层施加L1正则，通过mode调控lambda静态/动态
        else:
            lam, l1_loss = l1_penalty(model, epoch, lam, mode)
            l1_loss = l1_loss.to(device = ce_loss.device,dtype= ce_loss.dtype)
            total_loss = ce_loss * imgs.size(0) + l1_loss
        correct_train += (pred.argmax(dim=1) == labels).sum().item()

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        ce_loss_sum += ce_loss.item()

    if scheduler is not None:
        scheduler.step()
    avg_train_loss = ce_loss_sum / len2
    train_acc = correct_train / len2

    return avg_train_loss, train_acc, lam