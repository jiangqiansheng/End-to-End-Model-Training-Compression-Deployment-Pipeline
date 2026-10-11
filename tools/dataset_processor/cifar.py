import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset, Subset, random_split

def cifar_div(path:str, train_ratio:float, seed:int):
    # 训练集：带随机裁剪+水平翻转增强，输出尺寸固定32×32
    train_transform = transforms.Compose([
            transforms.RandomCrop(size=32, padding=4),  # 先四周填充4像素，再裁剪32，尺寸不变
            transforms.RandomHorizontalFlip(p=0.5),     # 50%概率左右翻转，扩充样本
            transforms.ToTensor(),                     # PIL图片转[0,1]张量 (C,H,W)
            # CIFAR10官方归一化均值方差
            transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
        ])

    # 验证集：无任何增强，仅归一化，保证指标真实可信
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
    ])

    # ========== 只加载一次原始CIFAR10，transform=None ==========
    full_train_raw = datasets.CIFAR10(
        root=path, 
        train=True, 
        download=True,  # 只有第一次需要True，后续False
        transform=None
    )

    total_num = len(full_train_raw)
    train_num = int(total_num * train_ratio)
    val_num = total_num - train_num

    generator = torch.Generator().manual_seed(seed)
    train_idx_subset, val_idx_subset = random_split(full_train_raw, [train_num, val_num], generator=generator)

    # 训练子集：使用aug增强；验证子集：使用无增强
    train_ds = TransformWrapper(train_idx_subset, transform=train_transform)
    val_ds = TransformWrapper(val_idx_subset, transform=val_transform)
    return train_ds, val_ds

# 包装类：对subset动态施加transform
class TransformWrapper(Dataset):
    def __init__(self, base_subset, transform):
        self.base_subset = base_subset
        self.transform = transform

    def __len__(self):
        return len(self.base_subset)

    def __getitem__(self, idx):
        img_pil, label = self.base_subset[idx]
        if self.transform is not None:
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = img_pil
        return img_tensor, label

