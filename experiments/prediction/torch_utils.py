"""
PyTorch 训练工具: DataLoader、带早停的训练循环、批量预测。

损失函数是可插拔的 (论文 PC-PBT 口径), 统一签名:

    criterion(y_pred_raw, y_true, extra) -> (loss, log_dict)

    y_pred_raw : (B, H) 网络输出 (残差模式下模型已合成 base+Δ, 即最终输出)
    y_true     : (B, H) 实测值 (p.u.)
    extra      : dict, 由 extra_builder(X, batch_extras) 逐 batch 构造, 可含
                 "p_cs" : (B, H) 逐预测步物理上界 (p.u.), piem 模式必需
                 "base" : (B, 1) 或 (B, H) 残差基准, 可为 None
                 "y_pred_is_delta": bool, True 表示 y_pred_raw 仍是增量 Δ,
                                   需要加上 base 才是最终输出
    log_dict   : 各分项损失 (total / peak / phy 等), 写进 history json

支持的 mode:
    "mse"       纯 MSE 基线 —— 与改动前的实现完全一致 (逐位相同)
    "piem"      L_total = L_peak + λ_phy · L_phy (论文 Eq. 15a)
    "piem_asym" 在 piem 基础上叠加结算口径的非对称权重 (高估罚得重)

注意: 不要用 Apple GPU (MPS) 训练, 实测 PyTorch 2.4 在 MPS 上训练该模型不收敛。
"""

import copy
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# criterion 与 extra_builder 的类型别名
Criterion = Callable[[torch.Tensor, torch.Tensor, dict], tuple[torch.Tensor, dict]]
ExtraBuilder = Callable[[torch.Tensor, list], dict]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                z: np.ndarray | None = None, ts_idx: np.ndarray | None = None) -> DataLoader:
    """构造 DataLoader。

    z 是可选的逐样本附加量 (如物理包络 P_cs), ts_idx 是可选的样本索引 (在训练
    循环里按索引取目标时刻的时间戳, 从而构造逐预测步的物理上界 P_cs)。
    两者都可选; 都不给时 DataLoader 与原来完全一致 (只返回 x, y), 所以
    --mode mse 的行为逐位不变。
    """
    tensors = [torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)]
    if z is not None:
        tensors.append(torch.as_tensor(z, dtype=torch.float32))
    if ts_idx is not None:
        tensors.append(torch.as_tensor(ts_idx, dtype=torch.long))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------------------
# 损失函数工厂
# ---------------------------------------------------------------------------
def mse_criterion(y_pred_raw: torch.Tensor, y_true: torch.Tensor,
                  extra: dict | None = None) -> tuple[torch.Tensor, dict]:
    """基线口径: 纯 MSE。数值与改动前的 nn.MSELoss()(pred, y) 完全一致。

    log_dict 返回空 dict —— 这样 --mode mse 的 history json 与改动前逐位一致。
    """
    loss = nn.MSELoss()(y_pred_raw, y_true)
    return loss, {}


def piem_criterion(cfg, asymmetric: bool = False) -> Criterion:
    """构造 PIEM 判据 (论文 Eq. 15a)。

    L_total = L_peak(y, project(y_raw, P_cs)) + λ_phy · L_phy(y_raw, P_cs)

    - L_phy 作用在**未投影**的 y_raw 上 (给梯度), 硬投影作用在最终输出上 (给可行);
    - 峰值权重 W(y) 由实测值 y 决定, 不参与反向传播;
    - 残差模式下, 若 extra["y_pred_is_delta"] 为 True, 先合成最终输出 (base + Δ)
      再送进损失 —— 物理约束与峰值损失作用在最终输出上。
    """
    from experiments.prediction import piem  # 局部导入, 避免与 piem 形成导入环

    loss_mod = piem.PIEMLoss(cfg, asymmetric=asymmetric)

    def criterion(y_pred_raw: torch.Tensor, y_true: torch.Tensor,
                  extra: dict | None = None) -> tuple[torch.Tensor, dict]:
        extra = extra or {}
        p_cs = extra.get("p_cs")
        if p_cs is None and cfg.use_physical:
            raise ValueError("PIEM 模式需要 extra['p_cs'] (形状 (B, H) 的物理上界)")
        y_final = piem.compose_final(y_pred_raw, extra)
        loss, parts = loss_mod.forward_with_parts(y_true, y_final, p_cs)
        return loss, parts

    return criterion


def build_criterion(mode: str, piem_cfg=None) -> Criterion:
    """按 mode 构造损失函数。

    mode = "mse"       -> 纯 MSE (基线)
    mode = "piem"      -> L_peak + λ_phy·L_phy
    mode = "piem_asym" -> piem + 非对称权重 (高估罚得重, 系数惰性读自调度层 config.py)

    消融模式 (2026-11, 由 PIEMConfig 的两个开关控制, 判据本身仍是 PIEMLoss):
    mode = "piem_nophy" -> 去物理一致性 (use_physical=False): 无 P_cs / 无硬投影 /
                            无 L_phy / 不裁剪目标, 只保留峰值感知加权
    mode = "piem_nopeak"-> 去峰值感知 (use_peak_weight=False): W(y) ≡ 1,
                            保留硬投影 + L_phy + 目标裁剪
    """
    mode = (mode or "mse").lower()
    if mode == "mse":
        return mse_criterion
    if mode in ("piem", "piem_asym", "piem_nophy", "piem_nopeak"):
        if piem_cfg is None:
            raise ValueError(f"mode={mode} 需要 PIEMConfig")
        return piem_criterion(piem_cfg, asymmetric=(mode == "piem_asym"))
    raise ValueError(f"未知的损失模式: {mode!r}")



def run_epoch(model, loader, device, optimizer=None, desc=None, criterion=None,
              extra_builder: ExtraBuilder | None = None) -> tuple[float, dict]:
    """跑一个 epoch, 返回 (平均损失, 各分项损失的均值)。

    optimizer 为 None 时只评估。默认损失是纯 MSE; 传入 criterion 后使用可插拔损失:

        criterion(y_pred_raw, y_true, extra) -> (loss, log_dict)

    extra 由 extra_builder(X, batch_extras) 构造 (batch_extras 是 loader 里除 x, y
    之外的张量, 已放到 device 上), 例如携带 P_cs (B, H) 与残差基准 base。
    没有 extra_builder 时 extra 为空 dict。
    """
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    parts_sum: dict[str, float] = {}
    batches = tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True) if desc else loader
    with torch.set_grad_enabled(training):
        for batch in batches:
            X, y = batch[0].to(device), batch[1].to(device)
            extra_tensors = [t.to(device) for t in batch[2:]]
            pred = model(X)
            if criterion is None:
                loss = nn.MSELoss()(pred, y)
                log: dict = {}
            else:
                extra = extra_builder(X, extra_tensors) if extra_builder else {}
                loss, log = criterion(pred, y, extra)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
            n += 1
            for k, v in (log or {}).items():
                parts_sum[k] = parts_sum.get(k, 0.0) + float(v)
            if desc:
                batches.set_postfix(loss=f"{total / n:.5f}")
    avg_parts = {k: v / max(n, 1) for k, v in parts_sum.items()}
    return total / max(n, 1), avg_parts


def train_with_early_stop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float,
    max_epochs: int = 20,
    patience: int = 5,
    device: torch.device | None = None,
    progress: bool = False,
    criterion=None,
    extra_builder: ExtraBuilder | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Adam + ReduceLROnPlateau, 验证损失连续 patience 个 epoch 不下降就停止, 返回验证集最优的权重。

    criterion / extra_builder 的含义见 run_epoch。history 里每个 epoch 额外带上
    "train_parts" / "val_parts" (各分项损失), 便于复盘 phy / peak 的贡献;
    纯 MSE 模式下这两个字段为空, history 结构与改动前一致。
    """
    device = device or get_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history, best_loss, best_state, no_improve = [], float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        desc = f"Epoch {epoch}/{max_epochs}" if progress else None
        train_loss, train_parts = run_epoch(model, train_loader, device, optimizer, desc,
                                            criterion, extra_builder)
        val_loss, val_parts = run_epoch(model, val_loader, device, criterion=criterion,
                                        extra_builder=extra_builder)
        scheduler.step(val_loss)
        entry = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                 "lr": optimizer.param_groups[0]["lr"], "time_sec": time.time() - t0}
        if train_parts:
            entry["train_parts"] = train_parts
        if val_parts:
            entry["val_parts"] = val_parts
        history.append(entry)

        improved = val_loss < best_loss
        if improved:
            best_loss, best_state, no_improve = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
        if progress:
            extra_txt = ""
            if val_parts:
                extra_txt = "  " + " ".join(f"{k}={v:.5f}" for k, v in val_parts.items())
            tqdm.write(f"Epoch {epoch:>2}/{max_epochs}  train_loss={train_loss:.5f}  val_loss={val_loss:.5f}  "
                       f"lr={history[-1]['lr']:.1e}  {history[-1]['time_sec']:.1f}s{extra_txt}"
                       + ("  * best" if improved else f"  (未提升 {no_improve}/{patience})"))
        if no_improve >= patience:
            if progress:
                tqdm.write(f"早停: 验证损失连续 {patience} 个 epoch 未提升")
            break

    model.load_state_dict(best_state)
    return model, history


def predict(model: nn.Module, X: np.ndarray, device: torch.device | None = None, batch_size: int = 512) -> np.ndarray:
    device = device or get_device()
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)).cpu().numpy())
    return np.concatenate(out, axis=0)
