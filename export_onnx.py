import torch
import onnx
from onnxsim import simplify
from model.resnet18 import ResNet18
import os

torch.set_num_threads(4)
device = torch.device("cpu")
OUT_DIR = "./output"
os.makedirs(OUT_DIR, exist_ok=True)

model = ResNet18(num_classes=10).to(device)
ckpt = os.path.join(OUT_DIR, "resnet18_pruned_finetuned.pth")
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()

dummy_input = torch.randn(1, 3, 32, 32)
raw_onnx = os.path.join(OUT_DIR, "resnet18_pruned_fp32.onnx")

with torch.no_grad():
    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx,
        opset_version=17,
        input_names=["image"],
        output_names=["pred"],
        do_constant_folding=True
    )

onnx_model = onnx.load(raw_onnx)
simplified_model, ok = simplify(onnx_model)
assert ok, "onnx simplify failed"
sim_onnx = os.path.join(OUT_DIR, "resnet18_pruned_fp32_sim.onnx")
onnx.save(simplified_model, sim_onnx)
print(f"导出+化简完成：{sim_onnx}")