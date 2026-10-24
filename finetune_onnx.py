from coefficent.coef import SEED

from model.template import CompactResNet18
from tools.model_config import load_pruned_model_config

import os
import random
import numpy as np
import torch

import finetune_onnx
from onnxsim import simplify
import onnxscript
import onnxruntime as ort

if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #onnx导出只能在CPU上进行
    print(f"当前运行设备： {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)           # CPU种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)      # 当前GPU
        torch.cuda.manual_seed_all(SEED)  # 多GPU全部
        # 开启确定性算法，保证卷积等运算结果固定
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)   #强制全部算子走确定性实现

    #确定该项目内根目录作为基础路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    #创建模型参数保存路径"checkpoints/prune_resnet18"保存模型参数
    finetune_dir = os.path.join(base_dir, "checkpoints/finetune_resnet18")

    #模型、损失、优化器设置
    #读取剪枝后模型的通道配置
    config_path = os.path.join(base_dir, "checkpoints/prune_resnet18/pruning_config.json")
    (config, num_classes, hidden_channels_config) = load_pruned_model_config(config_path)
    #构建剪枝后通道模型
    model = CompactResNet18(num_classes=num_classes, hidden_channels_config= hidden_channels_config,).to(device)
    
    #加载微调后模型参数
    data_path = os.path.join(base_dir, "checkpoints/finetune_resnet18/best.pth")
    model.load_state_dict(torch.load(data_path, map_location=device))  

    # ====================== 导出ONNX（给边缘推理引擎使用） ======================
    model = model.cpu()
    model.eval() #固化全局均值方差、关闭dropout
    dummy_input = torch.randn(1, 3, 32, 32).cpu()  # 和cifar10输入图像尺寸相同
    #创建onnx保存文件夹
    onnx_export_path = os.path.join(base_dir, "onnx/resnet18_finetuned_fp32.onnx")
    os.makedirs(os.path.dirname(onnx_export_path),exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
        model,
        (dummy_input,),#多输入情景下，按位置关系传入，input_names列表里各元素
        onnx_export_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None, #固定输入图像尺寸为（1，3，32，32），若要支持动态尺寸的输入和输出，可设置为{input":{0:"batach_size"},output":{0:"batach_size"}}
        external_data= False #输出单个onnx，避免拆出外部数据。onnx.data;但单个onnx文件上限2GB，若模型参数太多则必须开启以拆分
        )
    print(f"ONNX模型导出完成：{onnx_export_path}")

    # ====================== pytorch与onnx精度对比 ======================
    #检查模型结构
    onnx_test = finetune_onnx.load(onnx_export_path)
    '''
    若要更进一步折叠常量数据，可使用onnxsim
    model_simp, check = simplyfy(model,
    check_n=3,
    skip_fuse_bn=True,          # 禁止onnxsim自己融合Conv+BN，留给quant_pre_process
    skip_optimization=False,
    # 下面这些是关键，按需开启
    no_eliminate_unused_initializer=False,
    no_shape_infer=False,
    skip_fuse_consecutive_conv=False,
    skip_fuse_matmul_add=True,  # 【非常推荐打开】禁止MatMul+Add融合（Transformer/ViT大头）
    skip_fuse_add_mul=True,     # 禁止Add、Mul这类element-wise互相融合
    skip_fuse_pad_conv=True)
    if not check:
         raise AssertionError(化简后模型输出不一致，不要保存该模型)  
    onnx.save(model_simp, ...)
    '''
    finetune_onnx.checker.check_model(onnx_test, full_check=True)
    print("ONNX模型结构检查通过")

    # ONNX Runtime加载onnx进行推理
    onnx_model = ort.InferenceSession(onnx_export_path, providers=["CPUExecutionProvider"])
    generator = torch.Generator(device = "cpu")
    generator.manual_seed(SEED)

    # 构造随机测试输入
    test_img = torch.randn(1,3,32,32, generator=generator, dtype=torch.float32).cpu()
    # PyTorch INT8模型推理
    with torch.no_grad():
        out_pytorch = model(test_img).numpy()

    input_name = onnx_model.get_inputs()[0].name
    output_name = onnx_model.get_outputs()[0].name
    out_onnx = onnx_model.run([output_name], {input_name: test_img.numpy()})[0]

    # 检测pytorch模型与onnx输出形状是否一致
    if out_pytorch.shape != out_onnx.shape:
        print("Pytorch与ONNX输出形状不一致")
    else:
        print(f"模型输出形状为{out_pytorch.shape}")

    #查看onnx与pytorch预测结果
    pred_pytorch = np.argmax(out_pytorch, axis = 1)
    pred_onnx = np.argmax(out_onnx, axis = 1)
    print(f"Pytorch模型输出形状为{pred_pytorch},onnx模型输出形状为{pred_onnx}")

    # 计算最大误差
    max_error = np.max(np.abs(out_pytorch - out_onnx))
    print(f"PyTorch与ONNX输出最大误差：{max_error:.6f}")

    

