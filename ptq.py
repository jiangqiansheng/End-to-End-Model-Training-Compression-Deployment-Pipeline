import numpy as np
import os
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ========== 校准数据集读取器（必须继承CalibrationDataReader）==========
# 作用：PTQ量化的时候，反复读取少量校准图片，跑模型收集每层激活范围
class ResNetCalibrationReader(CalibrationDataReader):
    def __init__(self, dataloader, input_name="input"):
        self.dataloader = dataloader
        self.input_name = input_name
        self.iter = iter(self.dataloader)

    def get_next(self, session):
        try:
            # 拿一批图片，只取图像，不需要label
            imgs, _ = next(self.iter)
            # 转numpy，onnx输入是numpy数组
            return {self.input_name: imgs.numpy()}
        except StopIteration:
            # 数据集读完，返回None，校准结束
            return None


if __name__ == "__main__":
    # ========== 2. 构建校准集（少量样本！不用全部验证集，100~500张足够）==========
    # 注意：预处理必须和推理时完全一致！非常关键！
    transform_val = transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
    ])
    # 取验证集一部分做校准，不需要标签
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_path = os.path.join(base_dir, "data/raw_data")
    calib_dataset = datasets.CIFAR10(root=raw_data_path, train=False, download=True, transform=transform_val)
    # batch_size=1，不要开shuffle！
    calib_loader = DataLoader(calib_dataset, batch_size=1, shuffle=False, num_workers=0)
    reader = ResNetCalibrationReader(calib_loader, input_name="input")

    # ========== 3. 执行静态PTQ量化 ==========
    output_dir = os.path.join(base_dir, "onnx")
    int8_onnx_path = os.path.join(output_dir, "resnet18_ptq_int8.onnx")
    fp32_onnx_path = os.path.join(output_dir, "resnet18_finetune_fp32.onnx")

    quantize_static(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ, # 输出带Q/DQ节点的标准ONNX，ORT、NCNN、Vitis都支持
        activation_type=QuantType.QUInt8, #激活张量（输出）量化为0~255的int8整数，适配激活函数relu
        weight_type=QuantType.QInt8,
        # 校准算法：MinMax简单稳定；Entropy(KL散度)精度更好，CNN推荐KL
        calibrate_method="Entropy",
        per_channel=False, # True:各通道张量共享scale，量化精度更高，但不支持vitis DPU;False:相当于per_tensor，模型每层所有数据共享scale，精度下降更大
        enable_dpu = True #开启DPU硬件感知，自动适配DPU算子约束
    
    )

    print(f"PTQ静态量化完成，INT8 ONNX保存在 {int8_onnx_path}")

     # ========== 4. fp32和Int8量化的onnx精度对比 ==========
    # FP32模型推理
    sess_fp32 = ort.InferenceSession(fp32_onnx_path)
    # INT8 PTQ模型推理
    sess_int8 = ort.InferenceSession(int8_onnx_path)

    # 随机测试输入
    test_img = np.random.randn(1,3,32,32).astype(np.float32)
    fp32_out = sess_fp32.run(["output"], {"input": test_img})[0]
    int8_out = sess_int8.run(["output"], {"input": test_img})[0]

    max_err = np.max(np.abs(fp32_out - int8_out))
    print(f"PTQ量化最大误差: {max_err:.6f}")