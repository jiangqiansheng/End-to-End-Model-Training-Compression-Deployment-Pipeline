import torch

def val(model, device, val_loader, criterion, len1, len2):
    # 验证阶段无梯度更新
    model.eval()
    total_val_loss = 0.0
    correct_val = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            pred = model(imgs)
            loss = criterion(pred, labels)
            total_val_loss += loss.item() * imgs.size(0)
            correct_val += (pred.argmax(dim=1) == labels).sum().item()

    avg_val_loss = total_val_loss / len2 #len1为数据集0维长度
    val_acc = correct_val / len2 #len2为加载张量0维长度
    return avg_val_loss, val_acc