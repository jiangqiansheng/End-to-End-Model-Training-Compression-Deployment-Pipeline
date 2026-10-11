import torch
import os

class earlystop:
    """
    不是早停（不看val_acc），而是看gamma分布是否稳定。
    连续 patience 轮，p50 的相对变化率 < rel_thresh，认为分化完成。
    """
    def __init__(self, filename:str, min_acc:float=0.89, warning_gap:float = 0.06, overfit_gap:float =0.08,  patience_gap: int = 3, patience:int = 5, min_delta:float = 0.01):
        self.patience1 = patience_gap
        self.patience2 = patience
        self.warning_gap = warning_gap
        self.overfit_gap = overfit_gap
        self.min_delta =min_delta
        self.min_acc = min_acc

        self.best_val_acc = 0.0
        self.warning = 0
        self.overfit = 0
        self.stable = 0
        self.best_path = os.path.join(filename, "best.pth")
        self.history = []       # 记录每轮p50
        self.overfitting = False
        self.converged = False

    def update(self, model, train_acc: float, val_acc: float) :
        #参数保存
        if val_acc >= self.best_val_acc + self.min_delta:
            self.best_val_acc == val_acc
            torch.save(model.state_dict(), self.best_path)
            self.stable = 0
        else: self.stable += 1

        #过拟合检测预警
        gap = abs(train_acc-val_acc)
        if gap > self.overfit_gap:
            self.overfit += 1
        else:
            self.overfit = 0
        if gap > self.warning_gap:
            self.warning +=1
        else:
            self.warning = 0
        if self.warning >=self.patience1:
            print("超过过拟合警戒线，密切关注")
        if self.overfit >=self.patience1:
            self.overfitting =True
            print("已出现明显过拟合，建议降低学习率，增强数据，适当增加dropout")
     
        if self.stable >= self.patience2:
            self.converged = True
            if val_acc < self.min_acc:
                print("模型已收敛，但精度仍未达到要求，建议停止训练检查学习率和权重衰减，评估模型参数和数据集适配性")
            else:
                print("模型已经入平台期，验证集精准度增长缓慢，精度达到要求，建议停止训练")