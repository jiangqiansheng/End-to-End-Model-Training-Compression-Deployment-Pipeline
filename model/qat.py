import torch.nn as nn
import torch.ao.quantization as quantization
# -------------------------- 2. 改造ResNet18，插入Quant/DeQuant Stub --------------------------
class QuantResNet18(nn.Module):
    def __init__(self, backbone, num_classes=10):
        super().__init__()
        self.base = backbone
        self.base.fc = nn.Linear(self.base.fc.in_features, num_classes)
        # 量化入口、出口标记
        self.quant = quantization.QuantStub()
        self.dequant = quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.base(x)
        x = self.dequant(x)
        return x