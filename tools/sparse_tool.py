import torch
import torch.nn as nn
import os
import numpy as np
import matplotlib.pyplot as plt 
from coefficent.coef import LAMBDA_L1

#Network‑Slimming 稀疏正则：仅惩罚layer里bn1层的BN.weight(gamma)
def l1_penalty(model: nn.Module, epoch: int, lam0: float, mode:str =None, warm_up:int = 5, target_sparsity:float = 0.3, threshold:float = 1e-3):
    device = next(model.parameters()).device
    bn1_list = collect_bn1(model)
    l1_sum = torch.tensor(0.0, device=device)
    for m in bn1_list:
        l1_sum += torch.sum(torch.abs(m.weight))
    sparsity, _ = all_gamma(bn1_list, threshold)
    if mode == "constant":
        return LAMBDA_L1, LAMBDA_L1*l1_sum
    elif mode == "dyanmic":
        lam = lam0
        if epoch > warm_up:
            if sparsity <target_sparsity:
                lam = lam0*1.1
            else:
                lam = lam0*0.9
            lam = max(0.1*lam0,min(10*lam0, lam))
            return lam, lam * l1_sum
    else:
        raise ValueError(f"参数mode输入错误，请检查mode字符串，仅支持'constant（静态lambda）'/'dynamic(动态lambda)'，当前输入为{mode}")

#仅采集layer里bn1层的BN.weight(gamma)
def collect_bn1(model: nn.Module):
    bn1_list = []
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and name.endswith(".bn1"):
            if "layer" in name:
             bn1_list.append(m)
    return bn1_list


#动态lambda确定,统计gamma分布，分析是否收敛
def all_gamma(bn_list, gamma_th = 1e-3):
    gamma_list = []
    for bn in bn_list:
        # 统计！detach，不要梯度
        g = bn.weight.detach().cpu()
        gamma_list.append(g)
    all_gammas = torch.cat(gamma_list)
    total_num = all_gammas.numel()
    below = torch.sum(all_gammas < gamma_th)
    sparsity = float(below / total_num)
    return sparsity, all_gammas

def update(self, epoch, path, mode:str, sparsity, all_gammas):
        if mode == "constant":
            self.contant_update(all_gammas, epoch)

#判断gamma参数是否分化稳定可以早停（稀疏训练强烈不建议早停）
class GammaChecker:
    """
    不是早停（不看val_acc），而是看gamma分布/模型稀疏度是否稳定。
    连续 patience 轮，p50 的相对变化率 < rel_thresh，认为分化完成。
    """
    def __init__(self, path, sparse_epoch, target_sparsity:float = 0.3, patience: int = 6, th_p50:float = 0.003, th_sparsity:float = 0.01, th_gap: float = 0.03):
        self.patience = patience
        self.th_p50 = th_p50
        self.th_sparsity = th_sparsity
        self.th_gap = th_gap
        self.sparse_epoch = sparse_epoch
        self.path = path
        self.target_sparsity = target_sparsity
        self.p50_history = []       # 记录每轮p50
        self.sparsity_history = []  #记录每轮sparsity
        self.gap_history = []       #记录每轮gap
        self.stable = False

    #判断lambda是定值还是动态，选取不同gamma收敛判断策略
    def update(self, epoch, mode:str, sparsity, all_gammas):
        if mode == "constant":
            self.contant_update(all_gammas, epoch)
        else:
            self.dynamic_update(sparsity)

    #固定lambda时gamma分化判断
    def contant_update(self, all_gammas, epoch) -> bool:
        np_g = all_gammas.numpy()
        #计算gamma25%、50%、75%分位数
        p25 = np.percentile(np_g, 25)
        p50 = np.percentile(np_g, 50)
        p75 = np.percentile(np_g, 75)
        print(f"  Gamma | P25:{p25:.4f}  P50:{p50:.4f}  P75:{p75:.4f}")
        g_path = os.path.join(self.path, f"gamma_ep{epoch:03d}.png")
        if epoch % 5 == 0 or epoch == self.sparse_epoch - 1:
            self.plot_gamma_hist(np_g, g_path)
        # 分化判据
        if p25 < 0.2 and p75 > 0.6:
            print("  [INFO] Gamma已出现双峰分化特征。")
        if p75 < 0.2:
            print(" [WARN] P75<0.2，gamma整体坍缩！lam太大，立即减半重训。")
        # 收敛判断:连续patience轮，p50变化幅值小于阈值
        self.p50_history.append(p50)
        if len(self.p50_history) < self.patience + 1:
            return False
        # 取最近 patience 轮，计算相对变化
        recent = self.p50_history[-(self.patience + 1):]
        base = recent[0] + 1e-8
        max_rel_change = max(abs(x - recent[0]) / base for x in recent[1:])
        if max_rel_change < self.th_p50:
            print("p50参数进入平台期，gamma参数分化完成，检查{g_path}图片，查看双峰分化情况")
            self.stable = True
        else:
            self.stable = False

    #绘制可视化p25,p50,p75分布图
    def plot_gamma_hist(self, gamma_arr, save_name="gamma_hist.png"):
        plt.figure(figsize=(7,4))
        plt.hist(gamma_arr, bins=80)
        plt.xlabel("abs(gamma)")
        plt.ylabel("count")
        plt.title("Downsample BN Gamma Absolute Value Distribution")
        plt.savefig(save_name)
        plt.close()

    #lambda为动态时判断gamma收敛
    def dynamic_update(self, sparsity):
        self.sparsity_history.append(sparsity)
        gap = abs(sparsity - self.target_sparsity)
        self.gap_history.append(gap)
        if len(self.sparsity_history) < self.patience + 1:
            return False
        # 取最近 patience 轮，计算相对变化
        recent = self.sparsity_history[-(self.patience + 1):]
        base = recent[0] + 1e-8
        max_sparsity_change = max(abs(x - recent[0]) / base for x in recent[1:])
        max_gap_change = max(self.gap_history[-self.patience :])
        if max_sparsity_change < self.th_sparsity:
            if max_gap_change < self.th_gap:
                print("模型bn1层稀疏率已稳定，且达到目标稀疏率，可以早停")
            else:
                print("模型bn1层稀疏率已稳定，但未达到目标稀疏率，建议检查L1正则对象分组和lambda设置，评估模型容量和目标稀疏率")
            self.stable = True
        else:
            self.stable = False
            self.plot_sparsity()


    def plot_sparsity(self):
        epoch_list = list(range(len(self.sparsity_history)))
        s_path = os.path.join(self.path, "real_sparsity.png")
        plt.figure(figsize=(10,5))
        # 绘制实际稀疏率随epoch变化曲线
        plt.plot(epoch_list, self.sparsity_history, label="actual sparsity(bn1 local)", color="#1f77b4", marker='o', markersize=3)
        # 绘制目标稀疏率水平基准线
        plt.axhline(y=self.target_sparsity, color='red', linestyle="--", label=f"target sparsity = {self.target_sparsity}")
        plt.xlabel("Epoch")
        plt.ylabel("Sparsity (bn1 local)")
        plt.title("Sparsity change until early‑stop")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        # 保存图片，同时也可以show
        plt.savefig("sparsity_curve.png", dpi=150)
        plt.close()

         