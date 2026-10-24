from coefficent.coef import SEED
import numpy as np
import os
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, 
                                      CalibrationMethod, QuantFormat, QuantType)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# ========== 校准数据集读取器（必须继承CalibrationDataReader）==========
# 作用：PTQ量化的时候，反复读取少量校准图片，跑模型收集每层激活范围
class ResNetCalibrationReader(CalibrationDataReader):
    def __init__(self, dataloader, input_name="input"):
        self.dataloader = dataloader
        self.input_name = input_name
        self.iter = iter(self.dataloader)

    def get_next(self):
        try:
            # 拿一批图片，只取图像，不需要label
            imgs, _ = next(self.iter)
            # 转numpy，onnx输入是numpy数组
            return {self.input_name: imgs.detach().cpu().numpy()}
        except StopIteration:
            # 数据集读完，返回None，校准结束
            return None

    def rewind(self):
        #多轮校准时需要重置游标，新建迭代器等价重置
        self.iter = iter(self.dataloader)

def softmax(logits:np.ndarray):
    row_max = np.max(logits, axis=-1, keepdims=True)
    exp_val = np.exp(logits - row_max)
    sum_exp = np.sum(exp_val, axis=-1,keepdims=True)
    return exp_val/sum_exp

if __name__ == "__main__":
    # ONNX Runtime加载fp32 onnx进行推理
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fp32_raw_path = os.path.join(base_dir, "onnx/resnet18_finetuned_fp32.onnx")
    os.makedirs(os.path.dirname(fp32_raw_path),exist_ok=True)
    fp32_raw = ort.InferenceSession(fp32_raw_path, providers=["CPUExecutionProvider"])
    input_name = fp32_raw.get_inputs()[0].name    
    #构建校准集
    # 注意：预处理必须和推理时完全一致,不加数据增强
    test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
        ])
    raw_data_path = os.path.join(base_dir, "data/raw_data")
    test_dataset = datasets.CIFAR10(root=raw_data_path, train=False, download=True, transform=test_transform)
    calib_num = 500
    np.random.seed(SEED)
    calib_idx  = np.random.choice(len(test_dataset), size = calib_num, replace = False)
    calib_dataset = Subset(test_dataset, calib_idx)
    # 之前onnx导出时固定输入尺寸为（1，3， 32， 32），此处图片batch_size只能为1
    calib_loader = DataLoader(calib_dataset, batch_size=1, shuffle=False, num_workers=0)
    reader = ResNetCalibrationReader(calib_loader, input_name=input_name)

    #使用quant_pre_process进行形状推导和图优化
    print("使用quant_pre_process进行形状推导和图优化")
    fp32_advanced_path = os.path.join(base_dir, "onnx/finetuned_advanced_fp32.onnx")
    quant_pre_process(
        input_model = fp32_raw_path,
        output_model_path = fp32_advanced_path,
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=True
    )
    print(f"预处理完成，优化后浮点模型存储至：{fp32_advanced_path}")

    # 开启静态PTQ量化 
    print("开启静态PTQ量化")
    int8_onnx_path = os.path.join(base_dir, "onnx/ptq_int8.onnx")
    quant_params = {}
    quantize_static(
        model_input=fp32_advanced_path,
        model_output=int8_onnx_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ, # 输出带Q/DQ节点的标准ONNX，ORT、NCNN、Vitis都支持
        activation_type=QuantType.QUInt8, #激活张量（输出）量化为0~255的int8整数，适配激活函数relu
        weight_type=QuantType.QInt8,
        # 校准算法：MinMax简单稳定；Entropy(KL散度)精度更好，CNN推荐KL
        calibrate_method=CalibrationMethod.Entropy,
        per_channel=False, # True:各通道单独scale/zeropoint，量化精度更高，但很多vitis dpu不支持; False:每个卷积层所有数据共享scale，,zeropoint=0,精度下降更大
        extra_options=quant_params
    )
    print(f"PTQ静态量化完成，INT8 ONNX保存在 {int8_onnx_path}")

    #检查输出模型是否符合onnx基本规范
    int8_onnx = onnx.load(int8_onnx_path, load_external_data=False)
    onnx.checker.check_model(int8_onnx)
    print("INT8 ONNX校验通过")

    #对比ptq量化前后文件大小
    size_fp32_raw = os.path.getsize(fp32_raw_path)/1024/1024
    size_fp32_advanced = os.path.getsize(fp32_advanced_path)/1024/1024
    size_ptq_int8 = os.path.getsize(int8_onnx_path)/1024/1024
    print(f"fp32_raw_onnx:{size_fp32_raw}MB")
    print(f"fp32_advanced_onnx:{size_fp32_advanced}MB")
    print(f"ptq_int8_onnx:{size_ptq_int8}MB")

    #fp32和Int8量化的onnx精度对比 
    # FP32模型推理
    sess_fp32 = ort.InferenceSession(fp32_raw_path)
    # INT8 PTQ模型推理
    sess_int8 = ort.InferenceSession(int8_onnx_path)
    # 随机测试输入
    test_img = np.random.randn(1,3,32,32).astype(np.float32)
    fp32_logits = sess_fp32.run(["output"], {"input": test_img})[0]
    int8_logits = sess_int8.run(["output"], {"input": test_img})[0]
    fp32_prob = softmax(fp32_logits)
    int8_prob = softmax(int8_logits)
    max_err = np.max(np.abs(fp32_prob - int8_prob))
    fp32_pred = np.argmax(fp32_logits, axis=-1)
    int8_pred = np.argmax(int8_logits, axis=-1)
    print(f"fp32onnx预测结果为{fp32_pred}，int8onnx预测结果为{int8_pred},PTQ量化最大概率误差: {max_err:.6f}")