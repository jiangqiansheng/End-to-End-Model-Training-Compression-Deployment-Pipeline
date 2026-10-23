from coefficent.coef import BATCH_SIZE,NUM_CLASSES,TRAIN_RATIO,SEED,QAT_EPOCH,LR_QAT,WEIGHT_DECAY,QAT_PATIENCE_GAP,QAT_PATIENCE,QAT_WARNING,QAT_OVERFITTING,FREEZE_OBSERVER
from model.template import CompactResNet18
import os
import sys
import csv
import copy
import json
import random
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from torch.utils.data import random_split, DataLoader
from tools.dataset_processor.cifar import cifar_div
from tools import train, val, earlystop
from tools.model_config import load_pruned_model_config

from torch.ao.quantization import get_default_qat_qconfig_mapping #手写算子配置要要导入QConfig, FakeQuantize, QConfigMapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx #自定义校准算法可导入HistogramObserver（KL散度，等价于CalibrationMethod.Entropy）,
                                                                        #PerChannelMinMaxObserver(minmax校准，等价于CalibrationMethod.MinMax)
import onnxruntime as ort

def select_quantization_backend():
    supported_engines = torch.backends.quantized.supported_engines
    backend_priority = ("x86", "fbgemm", "qnnpack","onednn") #onednn:intel cpu部署 qnnback:arm cpu部署
    for backend in backend_priority:
        if backend in supported_engines:
            torch.backends.quantized.engine = backend
            return backend

    raise RuntimeError(
        f"No supported quantization backend found: {supported_engines}"
    )

def prepare_qat_model(float_model, backend, device):
    qconfig_mapping = get_default_qat_qconfig_mapping(backend) #pytorch私有隐式量化算子，用于x86服务器、ARM手机CPU部署

    '''
    #若qat量化的目标也是用于vitis ai等边缘设备部署部署，则需要手写qconfig_mapping策略以等效于ort里QDQ显式量化
    #手写量化策略不会经过fp32 pytorch-> fp32 onnx-> int8 onnx,直接等效fp32 pytorch-> int8 onnx，因此手写配置要适配目标DPU内核
    # activate： 
    act_fake_quant = FakeQuantize(
    observer=HistogramObserver, #等效于calibrate_method=CalibrationMethod.Entropy，
                                #若改为PerChannelMinMaxObserver则等效于calibrate_method=CalibrationMethod.MinMax
    dtype=torch.quint8,
    qscheme=torch.per_tensor_affine, #张量级非对称量化, ORT quantize_static默认该项不变
    reduce_range=False   # ORT quantize_static默认False
    )

    # weight：
    weight_fake_quant = FakeQuantize(
        observer=PerChannelMinMaxObserver, #ORT quantize_static默认该项不变
        dtype=torch.qint8,
        qscheme=torch.per_tensor_symmetric #等效于per_channel=True，逐通道对称，精度更高但不适配vitis dpu
                                            #若改为torch.per_tensor_symmetric则等效于per_channel=False,张量级对称量化，整层四维权重共用scale,zeropoint=0
    )
    my_qconfig = QConfig(activation=act_fake_quant, weight=weight_fake_quant)
    qconfig_mapping = QConfigMapping().set_global(my_qconfig)
    #之后流程不变，但不用convert_fx，直接使用torch.onnx.export导出int8 onnx交由vitis ai编译部署
    qat_model.cpu()
    qat_model.eval()
    dummy_input = torch.randn(1, 3, 32, 32).cpu() 
    #创建onnx保存文件夹
    onnx_export_path = os.path.join(base_dir, "onnx/qat_int8.onnx")
    os.makedirs(os.path.dirname(onnx_export_path),exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
        qat_model,
        (dummy_input,)
        onnx_export_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None, 
        external_data= False 
        )
    
    '''

    example_inputs = (torch.randn(1, 3, 32, 32).cpu(),)

    float_model = copy.deepcopy(float_model).cpu()
    float_model.train()

    with torch.no_grad():
        output = float_model(*example_inputs)
    if output.shape != (1, NUM_CLASSES):
        raise RuntimeError(f"Unexpected model output shape: {output.shape}")

    qat_model = prepare_qat_fx(
        float_model,
        qconfig_mapping,
        example_inputs, #必须传入元组
    )
    qat_model = qat_model.to(device)
    return qat_model

def save_json(data, path):
        os.makedirs(os.path.dirname(path),exist_ok=True)
        with open(path,"w",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=4)

if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备： {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    #确定该项目内根目录作为基础路径
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 使用tools/dataset_processor/cifar.py里的cifar得到训练集和验证集，仅训练集增强
    root = os.path.join(base_dir, "data/raw_data")
    train_ds, val_ds = cifar_div(root, TRAIN_RATIO, SEED)
    len_tds = len(train_ds)
    len_vds = len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    len_tload = len(train_loader)
    len_vload = len(val_loader)

    #读取剪枝后模型的通道配置
    config_path = os.path.join(base_dir, "checkpoints/prune_resnet18/pruning_config.json")
    (config, num_classes, hidden_channels_config) = load_pruned_model_config(config_path)
    #构建剪枝后通道模型
    ori_model = CompactResNet18(num_classes=num_classes, hidden_channels_config= hidden_channels_config,).to(device)
    
    #加载微调后模型参数
    data_path = os.path.join(base_dir, "checkpoints/finetune_resnet18/best.pth")
    ori_model.load_state_dict(torch.load(data_path, map_location=device))  

    # -------------------------- 3. QAT 配置 & Prepare模型 --------------------------
    backend = select_quantization_backend()
    qat_model = prepare_qat_model(ori_model, backend, device)

    #创建模型参数保存路径"checkpoints/qat_resnet18"保存模型参数
    qat_dir = os.path.join(base_dir, "checkpoints/qat_resnet18")
    os.makedirs(qat_dir, exist_ok=True)
    #创建早停实例检测过拟合和模型精度收敛程度，同时保存训练后精度最高参数best.py
    stop_acc = earlystop.earlystop(qat_dir, 0.89, warning_gap = QAT_WARNING, overfit_gap =QAT_OVERFITTING, patience_gap = QAT_PATIENCE_GAP, patience = QAT_PATIENCE)

    #设置损失器和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # 微调阶段仍关闭全部bn层weight_decay,weight_decay较预训练保持不变或轻微增大抑制过拟合
    decay_params = []
    no_decay_params = []
    for n, p in qat_model.named_parameters():
        if not p.requires_grad:
            continue
        if ".bn" in n:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = optim.AdamW([
        {"params": decay_params, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0}
    ], lr=LR_QAT)
    scheduler = None #qat阶段模型已非常敏感，余弦退火反而会加剧震荡

    #epoch在6~10之间，重训代价小，无需断点续训

    #可视初始化
    log_dir = os.path.join(base_dir, "runs/qat_resnet18/train_log")
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

    # 初始化CSV表头，仅首次创建文件时写入
    fp = os.path.join(base_dir, "logs/resnet18/qat_log.csv")
    os.makedirs(os.path.dirname(fp),exist_ok=True)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    best_val_acc = 0.0
    start_epoch = 0
    
    #无需l1正则
    mode = None
    lam = 0.0

    #开始微调
    epochs = QAT_EPOCH
    for epoch in range(start_epoch, epochs):
        #后期冻结观测器，稳定量化参数
        if epoch >= FREEZE_OBSERVER:
            qat_model.apply(torch.ao.quantization.disable_observer)
        #训练阶段
        l1_loss = torch.tensor(0.0, device = device)
        avg_train_loss, train_acc, _ = train.train(qat_model, epoch, device, train_loader, criterion, mode, lam, optimizer, scheduler, len_tload, len_tds)
        # 验证阶段
        avg_val_loss, val_acc = val.val(qat_model, device, val_loader, criterion, len_vload, len_vds)

        # 保存数据
        train_loss_list.append(avg_train_loss)
        val_loss_list.append(avg_val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        # Tensorboard写入
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        writer.add_scalar("Acc/Train", train_acc, epoch)
        writer.add_scalar("Acc/Val", val_acc, epoch)

        # 追加写入CSV
        with open(fp, "a", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([epoch+1, avg_train_loss, avg_val_loss, train_acc, val_acc])

        print(f"Epoch:{epoch+1} | TrainLoss:{avg_train_loss:.4f} | ValLoss:{avg_val_loss:.4f} | TrainAcc:{train_acc:.4f} | ValAcc:{val_acc:.4f}")

        # 保存权重，判断模型是否过拟合
        stop_acc.update(qat_model, train_acc, val_acc)
        #epoch太小，重训代价小，无需断点重训，仅保留最高精度参数并判断是否需要早停
        if stop_acc.overfitting:    
                print(f"验证集和训练集精度差值超过目标阈值{QAT_OVERFITTING}连续{QAT_PATIENCE_GAP}个epoch，不排除量化噪声影响，继续观察")
        #判断模型精度是否收敛
        if stop_acc.converged:
            print(f"验证集精度度已收敛，可以早停")
            break
        print("  ")

    writer.close()

    #训练结束自动绘制并保存高清图片 
    # 配置高清参数
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    except ValueError:
        print("警告：当前环境无SimHei黑体，Matplotlib中文可能乱码")

    # 绘制双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Loss曲线
    len_x = len(train_acc_list)
    ax1.plot(range(1, len_x+1), train_loss_list, label="train_loss")
    ax1.plot(range(1, len_x+1), val_loss_list, label="val_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train & Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy曲线
    ax2.plot(range(1, len_x+1), train_acc_list, label="train_acc")
    ax2.plot(range(1, len_x+1), val_acc_list, label="val_acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Train & Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    #创建图片保存文件夹,保存精度损失变化曲线
    png_path = os.path.join(base_dir, "pngs/qat")
    os.makedirs(png_path,exist_ok=True)
    loss_acc_path = os.path.join(png_path, "loss_acc_curve.png")
    plt.savefig(loss_acc_path)
    plt.close()
    print(f"曲线图已自动保存在{loss_acc_path}")

    #对模型真int8量化，保存量化后参数
    qat_model.cpu()
    qat_model.eval()
    quantized_model = convert_fx(qat_model) #真正量化，融合conv和bn层，convert后模型只能在cpu训练,但属于pytorch私有量化，不支持QDQ
    # 保存量化模型
    quantized_path = os.path.join(qat_dir, "int8_resnet18_qat.pth")
    torch.save(quantized_model.state_dict(), quantized_path)
    print(f"QAT完成，已导出INT8量化模型参数到{quantized_path}")

    '''
    或用这种方法直接保存冻结算子顺序、张量形状、分支路径的模型，在其它文件直接加载，但无法访问参数、剪枝训练
    dummy_input = torch.randn(1,3,224,224)
    scripted_model = torch.jit.trace(quant_model, dummy_input)
    torch.jit.save(scripted_model, "qat_convertfx_int8.pt")
    # ====== 在另一个py文件加载 ======
    loaded_model = torch.jit.load("qat_convertfx_int8.pt")
    使用时不需再写loaded_model.eval()
    '''

    #检测conv和bn层是否融合成功
    # convert之后打印模型模块，看还有没有BatchNorm2d
    for name, module in quantized_model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            print(f"️ BN没有被融合：{name}")


    '''为保证其它模型里精准重构本次QAT量化的模型实例，需重载时须用同一模型结构、同一 backend、
    同一 qconfig 重新 prepare_qat_fx，再加载 prepared_state_dict，convert_fx 后
    再加载 quantized_state_dict；具体 state_dict 键兼容性需在当前版本验证。
    '''
    metadata = {
        "backend": backend,
        "supported_engines": list(torch.backends.quantized.supported_engines),
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "input_shape": [1, 3, 32, 32],
        "qconfig_mapping": "get_default_qat_qconfig_mapping(backend)"
    }
    config_path = os.path.join(qat_dir, "resnet18_qat_config.json")
    save_json(metadata, config_path)

