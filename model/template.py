import torch
import torch.nn as nn

class CompactBasicBlock(nn.Module):
    """
    与原始 BasicBlock 的主要区别：
        原始：
        in -> out -> out
        Compact：
        in -> hidden -> out
    hidden_channels 是经过 Network Slimming 后保留下来的内部通道数。 对应：
        conv1.out_channels
        ==
        bn1.num_features
        ==
        conv2.in_channels
    """
    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels=None,
        stride=1,
    ):
        super().__init__()

        # 如果没有指定 hidden_channels，
        # 默认使用 out_channels。
        if hidden_channels is None:
            hidden_channels = out_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.stride = stride

        # ----------------------------------------------------
        # 主分支
        # ----------------------------------------------------

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(hidden_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # ----------------------------------------------------
        # Shortcut
        # 注意：现在只剪 BN1 hidden channels，所以 block 的最终输出通道 out_channels没有变化, 因此 shortcut 完全按照原来的逻辑。
        # ----------------------------------------------------

        self.shortcut = nn.Sequential()

        if (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),

                nn.BatchNorm2d(
                    out_channels
                ),
            )

    def forward(self, x):

        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual

        out = self.relu(out)

        return out


class CompactResNet18(nn.Module):

    def __init__(
        self,
        num_classes=10,
        hidden_channels_config=None,
    ):
        super().__init__()

        # ----------------------------------------------------
        # 原始 stage 输出宽度保持不变
        # ----------------------------------------------------

        stage_channels = {
            "layer1": 64,
            "layer2": 128,
            "layer3": 256,
            "layer4": 512,
        }

        # ----------------------------------------------------
        # 如果没有提供 config，
        # 就恢复成普通 ResNet18。
        # ----------------------------------------------------

        if hidden_channels_config is None:

            hidden_channels_config = {
                "layer1": [64, 64],
                "layer2": [128, 128],
                "layer3": [256, 256],
                "layer4": [512, 512],
            }

        # ----------------------------------------------------
        # Stem
        # ----------------------------------------------------

        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # ----------------------------------------------------
        # Layer 1
        # ----------------------------------------------------

        self.layer1 = self._make_layer(
            in_channels=64,
            out_channels=64,
            hidden_channels_list = hidden_channels_config["layer1"],
            stride=1,
        )

        # ----------------------------------------------------
        # Layer 2
        # ----------------------------------------------------

        self.layer2 = self._make_layer(
            in_channels=64,
            out_channels=128,
            hidden_channels_list = hidden_channels_config["layer2"],
            stride=2,
        )

        # ----------------------------------------------------
        # Layer 3
        # ----------------------------------------------------

        self.layer3 = self._make_layer(
            in_channels=128,
            out_channels=256,
            hidden_channels_list = hidden_channels_config["layer3"],
            stride=2,
        )

        # ----------------------------------------------------
        # Layer 4
        # ----------------------------------------------------

        self.layer4 = self._make_layer(
            in_channels=256,
            out_channels=512,
            hidden_channels_list = hidden_channels_config["layer4"],
            stride=2,
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)

        # ----------------------------------------------------
        # 因为 layer4 最终输出仍然是 512
        # 所以 FC 不需要改变。
        # ----------------------------------------------------
        self.fc = nn.Linear(
            512,
            num_classes,
            bias=True,
        )

    def _make_layer(self, in_channels, out_channels, hidden_channels_list, stride):
        if len(hidden_channels_list) != 2:
            raise ValueError(
                "当前 ResNet18 每个 stage 必须有 2 个 BasicBlock"
            )
        layers = []
        # --------------------------------------------
        # 第一个 block
        layers.append(
            CompactBasicBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                hidden_channels=
                    hidden_channels_list[0],
                stride=stride,
            )
        )

        # --------------------------------------------
        # 第二个 block
        # --------------------------------------------
        layers.append(
            CompactBasicBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                hidden_channels=
                    hidden_channels_list[1],
                stride=1,
            )
        )
        # --------------------------------------------
        # 下一 stage 的输入通道
        # --------------------------------------------
        self._current_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.dropout(x)
        x = torch.flatten(x,1)
        x = self.fc(x)
        return x