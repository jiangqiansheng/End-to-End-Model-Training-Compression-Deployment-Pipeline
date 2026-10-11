import torch
import torch.nn as nn

# 基础残差块 ResNet18使用BasicBlock
class BasicBlock(nn.Module):
    expansion = 1  # ResNet18/34 expansion=1; ResNet50+=4
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 主分支
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut分支：通道/尺寸不一致时用1x1卷积做映射
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):
        residual = self.shortcut(x)   # shortcut映射，保证和主输出维度完全相同

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual   # 维度严格相等，安全相加
        out = self.relu(out)   # 相加之后再激活，标准ResNet设计
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64
        # CIFAR‑10(32×32)：不用7×7+maxpool，改用3×3卷积，防止特征图太小
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # 4组残差块
        self.layer1 = self._make_layer(BasicBlock, 64,  2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 输出 B × 512 × 1 ×1
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(512, num_classes,bias=True)

    def _make_layer(self, block, out_channels, blocks_num, stride):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks_num):
            layers.append(block(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)          # [B,512,1,1]
        x = self.dropout(x)
        x = torch.flatten(x, 1)      # 从第1维开始展平，保留batch维度 [B,512]
        x = self.fc(x)
        return x


