"""
PIEM: 物理一致性包络 (Physical-consistency Envelope for PV) + 峰值感知损失。

参考 Solar Energy 期刊论文 (PC-PBT) 的两个可借鉴机制, 按本项目的 p.u. 口径实现:

    1) PIEM  (论文 Eq. 9a - 9d, 12 - 14c)
       用太阳几何 + 晴空 POA 辐照 + 组件温度修正 + 逆变器效率 + 衰减 + 额定容量
       构造"逐时刻动态物理上界" P_cs(t);
       训练时用 L_phy 软约束惩罚越界 (梯度可回传), 训练与推理都用
       project(x) = clip(x, 0, P_cs) 做硬投影 (逐点可行)。
       软约束给梯度、硬投影保证可行, 两者互补。

    2) Peak-aware Loss (论文 Eq. 16 - 17)
       W(y) = 1 + λ · exp((y - P_threshold) / P_rated), 对实测功率 y 加权 MSE,
       抑制"均值回归 / 削峰"偏差。

量纲约定 (重要):
    本项目标签是 power_pu = power_kw / CAPACITY_KW, 因此本文件所有功率量都是 p.u.,
    P_rated ≡ 1.0 p.u. (= 390 kW)。论文里的 MW / kW 量纲一律换成 p.u.。
    P_rated 必须取 1.0: 若误写成 390, 则 exp((y - P_threshold)/390) ≈ 1,
    峰值权重静默失效 (不会报错, 只是"看起来没效果"); L_phy 的归一化同理。

因果性 (严格):
    P_cs(t) 只允许使用
      - 目标时刻的日历/几何量 (由 timestamp 确定性算出, 不是未来观测), 以及
      - 输入窗口内已有的 temperature_c (特征 7) 与 ghi_wm2 (特征 6) 的最后一帧。
    绝不使用目标时刻的真实 GHI。夜间 (太阳高度角 ≤ 0) 直接令 P_cs = 0。

参数中的 [假设] 标记:
    LAT / LON / TZ          站址位置 (需按实际电站核对)
    GAMMA_P                 组件功率温度系数 (需查组件手册)
    ETA_INV / ETA_DEG       逆变器效率 / 组件衰减 (需按实际设备核对)
    NOCT                    组件标称工作温度 (需查组件手册)
    LAMBDA_PHY              物理损失权重 (论文未给具体值, 取量级相当的小权重)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:  # 正常以包方式导入 (python -m experiments.prediction.p5_train)
    from experiments.common import (CAPACITY_KW, PIEM_DEFAULT_IRRADIANCE,
                                    PIEM_DEFAULT_LAMBDA_PHY,
                                    PIEM_DEFAULT_PEAK_LAMBDA,
                                    PIEM_DEFAULT_PEAK_THRESHOLD, SITE_LAT,
                                    SITE_LON, SITE_TZ)
except ImportError:  # pragma: no cover - 直接以脚本方式导入时的兜底
    from ..common import (CAPACITY_KW, PIEM_DEFAULT_IRRADIANCE,
                          PIEM_DEFAULT_LAMBDA_PHY, PIEM_DEFAULT_PEAK_LAMBDA,
                          PIEM_DEFAULT_PEAK_THRESHOLD, SITE_LAT, SITE_LON,
                          SITE_TZ)

# ---------------------------------------------------------------------------
# 常量 (集中在这里, 便于复现与替换)
# ---------------------------------------------------------------------------
LAT = SITE_LAT            # [假设] 亳州 33.87 °N
LON = SITE_LON            # [假设] 亳州 115.78 °E
TZ = SITE_TZ              # [假设] 东八区
GAMMA_P = -0.0035         # [假设] 组件功率温度系数 /℃ (硅组件典型 -0.0035 ~ -0.0045)
ETA_INV = 0.97            # [假设] 逆变器效率
ETA_DEG = 1.0             # [假设] 组件综合衰减系数 (本项目数据已反映在实际功率里)
NOCT = 45.0               # [假设] 组件标称工作温度 ℃
P_RATED_PU = 1.0          # 额定功率, p.u. 口径恒为 1.0 (= CAPACITY_KW = 390 kW)

IRRADIANCE_MODES = ("ghi", "clearsky")


# ---------------------------------------------------------------------------
# 配置对象
# ---------------------------------------------------------------------------
@dataclass
class PIEMConfig:
    """PIEM 全部可复现参数。to_dict() 存进 *_piem.json, from_dict() 读回。"""

    # 站址与几何
    lat: float = LAT
    lon: float = LON
    tz: int = TZ
    capacity_kw: float = CAPACITY_KW
    # 包络参数 (论文 Eq. 9b - 9d)
    gamma_p: float = GAMMA_P
    eta_inv: float = ETA_INV
    eta_deg: float = ETA_DEG
    noct: float = NOCT
    p_rated_pu: float = P_RATED_PU
    # 损失权重
    lambda_phy: float = PIEM_DEFAULT_LAMBDA_PHY
    peak_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD
    peak_lambda: float = PIEM_DEFAULT_PEAK_LAMBDA
    # 辐照来源: ghi (窗口内历史 GHI, 默认) / clearsky (Haurwitz 晴空模型)
    irradiance: str = PIEM_DEFAULT_IRRADIANCE
    # 非对称权重 (piem_asym), 从调度层 config.py 读取
    over_penalty: float = 1.0
    under_penalty: float = 0.5
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PIEMConfig":
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in d.items() if k in known}
        extra = {k: v for k, v in d.items() if k not in known}
        cfg = cls(**kwargs)
        cfg.extra = extra
        return cfg

    def save(self, path: str | Path, **extra_meta) -> Path:
        path = Path(path)
        data = self.to_dict()
        data.update(extra_meta)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


DEFAULT_CONFIG = PIEMConfig()


# ---------------------------------------------------------------------------
# A. 太阳位置 (论文 Eq. 9a)
# ---------------------------------------------------------------------------
def solar_elevation(timestamps, lat: float = LAT, lon: float = LON, tz: int = TZ) -> np.ndarray:
    """太阳高度角的正弦值 sin(α) (论文 Eq. 9a)。

    输入 timestamps 为本地时区 (UTC+8) 的时间序列, 输出形状与输入一致。
    sin(α) ≤ 0 即太阳在地平线以下 (夜间)。

    步骤: 日角 B → 赤纬 δ → 均时差 EoT → 时间修正 TC → 真太阳时 LST → 时角 ω。
    """
    arr = np.asarray(timestamps)
    shape = arr.shape
    ts = pd.DatetimeIndex(pd.to_datetime(arr.reshape(-1)))
    n = ts.dayofyear.to_numpy().astype(float)
    b = 2 * np.pi * (n - 1) / 365.0
    delta = (0.006918 - 0.399912 * np.cos(b) + 0.070257 * np.sin(b)
             - 0.006758 * np.cos(2 * b) + 0.000907 * np.sin(2 * b)
             - 0.002697 * np.cos(3 * b) + 0.00148 * np.sin(3 * b))          # 赤纬 (rad)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(b) - 0.032077 * np.sin(b)
                    - 0.014615 * np.cos(2 * b) - 0.040849 * np.sin(2 * b))  # 均时差 (min)
    lstm = 15.0 * tz                                    # 本地标准经线 (°)
    tc = 4.0 * (lon - lstm) + eot                       # 时间修正 (min)
    lst = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0 + tc / 60.0   # 真太阳时 (h)
    omega = (lst - 12.0) * 15.0 * np.pi / 180.0        # 时角 (rad)
    la = np.deg2rad(lat)
    sin_a = np.sin(la) * np.sin(delta) + np.cos(la) * np.cos(delta) * np.cos(omega)
    return sin_a.reshape(shape)


def haurwitz_ghi(sin_alpha: np.ndarray) -> np.ndarray:
    """Haurwitz 晴空 GHI 模型 (W/m²), 不引入 pvlib。

    GHI_cs = 1098 · cosZ · exp(−0.057 / max(cosZ, 0.01)), 其中 cosZ = max(sinα, 0)。
    """
    cos_z = np.clip(np.asarray(sin_alpha, dtype=float), 0.0, 1.0)
    return 1098.0 * cos_z * np.exp(-0.057 / np.maximum(cos_z, 0.01))


# ---------------------------------------------------------------------------
# C. 组件温度 (论文 Eq. 10, NOCT 模型)
# ---------------------------------------------------------------------------
def module_temperature(Ta, G_poa, noct: float = NOCT) -> np.ndarray:
    """组件温度 T_c = T_a + (NOCT - 20) / 800 · G_poa (论文 Eq. 10)。

    T_a 为环境温度 (℃), G_poa 为平面总辐照 (W/m²)。
    """
    ta = np.asarray(Ta, dtype=float)
    g = np.asarray(G_poa, dtype=float)
    return ta + (noct - 20.0) / 800.0 * g


# ---------------------------------------------------------------------------
# D. 动态物理上界 (论文 Eq. 9b - 9d)
# ---------------------------------------------------------------------------
def _broadcast(arr, shape) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    try:
        return np.broadcast_to(a, shape)
    except ValueError as exc:  # pragma: no cover - 参数用错时给出可读报错
        raise ValueError(f"无法把形状 {a.shape} 广播到 {shape}") from exc


def dynamic_envelope(timestamps, Ta, G_poa, capacity_kw: float = CAPACITY_KW,
                      gamma_p: float = GAMMA_P, eta_inv: float = ETA_INV,
                      eta_deg: float = ETA_DEG, p_rated_pu: float = P_RATED_PU,
                      noct: float = NOCT, lat: float = LAT, lon: float = LON,
                      tz: int = TZ) -> np.ndarray:
    """逐时刻物理上界 P_cs (p.u.) (论文 Eq. 9b - 9d)。

        κ_T    = max(0, 1 + γ_P · (T_c - 25))
        P̃      = (G_poa / 1000) · κ_T · η_inv · η_deg      # 已是 p.u. (P_DC ≡ 1.0 p.u.)
        P_cs   = 0                若 sin(α) ≤ 0 (夜间)
        P_cs   = min(P_rated, P̃) 若 sin(α) > 0

    说明: capacity_kw 只用于把"kW 口径的额定容量"和"p.u. 口径"对应起来,
    数学上约掉 (P̃_kW = G/1000 · capacity_kw · κ_T · η_inv · η_deg, 再 / capacity_kw),
    所以 p.u. 口径下 P_DC ≡ 1.0, 不需要再乘 390。
    """
    sin_a = solar_elevation(timestamps, lat=lat, lon=lon, tz=tz)
    shape = sin_a.shape
    ta = _broadcast(Ta, shape)
    g = _broadcast(G_poa, shape)

    t_cell = module_temperature(ta, g, noct=noct)             # 论文 Eq. 10
    kappa = np.maximum(0.0, 1.0 + gamma_p * (t_cell - 25.0))
    p_tilde_pu = (g / 1000.0) * kappa * eta_inv * eta_deg     # 论文 Eq. 9c (p.u.)
    p_cs = np.minimum(p_rated_pu, p_tilde_pu)                 # 论文 Eq. 9d
    return np.where(sin_a > 0, p_cs, 0.0).astype(np.float64)


def build_p_cs(target_ts, ta_hist, ghi_hist, irradiance: str = "ghi",
               capacity_kw: float = CAPACITY_KW, gamma_p: float = GAMMA_P,
               eta_inv: float = ETA_INV, eta_deg: float = ETA_DEG,
               p_rated_pu: float = P_RATED_PU, noct: float = NOCT,
               lat: float = LAT, lon: float = LON, tz: int = TZ) -> np.ndarray:
    """按辐照来源构造 P_cs (p.u.), 训练与评估共用同一份实现。

    target_ts : (n, H) 目标时刻 (datetime64), 逐预测步展开
    ta_hist   : (n,)   环境温度 (℃), 来自输入窗口最后一帧 (反标准化)
    ghi_hist  : (n,)   GHI (W/m²), 来自输入窗口最后一帧 (反标准化)

    irradiance = "ghi"      : G_poa ≈ 窗口内历史 GHI (本数据 GHI 本身就是晴空曲线),
                              严格因果: 绝不使用目标时刻的真实 GHI。
    irradiance = "clearsky": G_poa 由 Haurwitz 晴空模型在目标时刻算出 (纯几何量)。

    [假设] POA ≈ GHI (未做倾角/反射修正)。
    """
    if irradiance not in IRRADIANCE_MODES:
        raise ValueError(f"irradiance 只能是 {IRRADIANCE_MODES}, 得到 {irradiance!r}")
    sin_a = solar_elevation(target_ts, lat=lat, lon=lon, tz=tz)
    if irradiance == "clearsky":
        g_poa = haurwitz_ghi(sin_a)
    else:  # ghi: 窗口内历史值, 沿预测步保持不变
        g_poa = _broadcast(np.asarray(ghi_hist, dtype=float)[:, None], sin_a.shape)
    g_poa = np.where(sin_a > 0, g_poa, 0.0)
    return dynamic_envelope(np.asarray(target_ts),
                             np.asarray(ta_hist, dtype=float)[:, None], g_poa,
                             capacity_kw=capacity_kw, gamma_p=gamma_p, eta_inv=eta_inv,
                             eta_deg=eta_deg, p_rated_pu=p_rated_pu, noct=noct,
                             lat=lat, lon=lon, tz=tz)


class PcsBuilder:
    """从标准化输入窗口 X 反算出 Ta / G_poa, 并构造 P_cs。

    X 为 (n, L, F) 的标准化输入 (与 p3 保存的 X_*.npy 同格式)。
    只取窗口最后一帧 —— 保证严格因果 (不使用目标时刻的真实天气)。
    """

    GHI_FEATURE = "ghi_wm2"
    TA_FEATURE = "temperature_c"

    def __init__(self, cfg: PIEMConfig, x_mean, x_std, feature_cols):
        self.cfg = cfg
        self.x_mean = np.asarray(x_mean, dtype=float)
        self.x_std = np.asarray(x_std, dtype=float)
        cols = list(feature_cols)
        self.i_ghi = cols.index(self.GHI_FEATURE)
        self.i_ta = cols.index(self.TA_FEATURE)

    def last_frame_weather(self, X) -> tuple[np.ndarray, np.ndarray]:
        """返回 (Ta, GHI) (℃, W/m²), 均来自输入窗口最后一帧。"""
        x = X.detach().cpu().numpy() if torch.is_tensor(X) else np.asarray(X)
        last = x[:, -1, :]
        ta = last[:, self.i_ta] * self.x_std[self.i_ta] + self.x_mean[self.i_ta]
        ghi = last[:, self.i_ghi] * self.x_std[self.i_ghi] + self.x_mean[self.i_ghi]
        return ta, ghi

    def build(self, target_ts, ta_hist, ghi_hist) -> np.ndarray:
        """构造 P_cs (p.u.), 形状与 target_ts 相同 (n, H)。"""
        c = self.cfg
        return build_p_cs(target_ts, ta_hist, ghi_hist, irradiance=c.irradiance,
                          capacity_kw=c.capacity_kw, gamma_p=c.gamma_p,
                          eta_inv=c.eta_inv, eta_deg=c.eta_deg,
                          p_rated_pu=c.p_rated_pu, noct=c.noct,
                          lat=c.lat, lon=c.lon, tz=c.tz)


# ---------------------------------------------------------------------------
# E. 物理一致性损失 (论文 Eq. 12 - 13)
# ---------------------------------------------------------------------------
def physical_loss(y_raw: torch.Tensor, p_cs, p_rated_pu: float = P_RATED_PU) -> torch.Tensor:
    """L_phy = mean( (V_low + V_up) / P_rated² ) (论文 Eq. 12 - 13)。

        V_low = max(0, -ŷ_raw)²      负值越界
        V_up  = max(0, ŷ_raw - P_cs)² 正向越界

    y_raw 是未投影的网络输出 (残差模式下 = base + Δ, 即最终输出), p_cs 与 y_raw 同形 (B, H)。
    """
    p_cs = torch.as_tensor(p_cs, dtype=y_raw.dtype, device=y_raw.device)
    v_low = torch.clamp(-y_raw, min=0.0) ** 2
    v_up = torch.clamp(y_raw - p_cs, min=0.0) ** 2
    return ((v_low + v_up) / (p_rated_pu ** 2)).mean()


# ---------------------------------------------------------------------------
# F. 硬投影 (论文 Eq. 14c)
# ---------------------------------------------------------------------------
def project(y_raw: torch.Tensor, p_cs) -> torch.Tensor:
    """ŷ = min(max(ŷ_raw, 0), P_cs), 逐元素 (论文 Eq. 14c)。训练与推理共用。"""
    p_cs = torch.as_tensor(p_cs, dtype=y_raw.dtype, device=y_raw.device)
    return torch.minimum(torch.clamp(y_raw, min=0.0), p_cs)


def project_tensor(y_raw: torch.Tensor, timestamps, Ta, G_poa, **kw) -> torch.Tensor:
    """评估脚本用的便利函数: 先算 P_cs 再投影。

    timestamps 为目标时刻 (datetime64), Ta / G_poa 为对应样本的历史环境温度 / 辐照。
    其余关键字参数透传给 build_p_cs。
    """
    p_cs = build_p_cs(timestamps, Ta, G_poa, **kw)
    return project(y_raw, torch.as_tensor(p_cs, dtype=y_raw.dtype, device=y_raw.device))


# ---------------------------------------------------------------------------
# G. 峰值感知权重与损失 (论文 Eq. 16 - 17)
# ---------------------------------------------------------------------------
def peak_weight(y: torch.Tensor, p_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD,
                lam: float = PIEM_DEFAULT_PEAK_LAMBDA, p_rated_pu: float = P_RATED_PU) -> torch.Tensor:
    """W(y) = 1 + λ · exp((y - P_threshold) / P_rated) (论文 Eq. 17)。

    y 是实测功率 (p.u.) —— 权重由真实值决定, 不是预测值。
    p_rated_pu 必须为 1.0: 若误用 390, exp((y-0.7)/390) ≈ 1, 权重失效。
    """
    return 1.0 + lam * torch.exp((y - p_threshold) / p_rated_pu)


class PeakAwareLoss(nn.Module):
    """L_peak = mean(W(y) · (y - ŷ)²) (论文 Eq. 16)。ŷ 应为投影后的预测。"""

    def __init__(self, p_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD,
                 lam: float = PIEM_DEFAULT_PEAK_LAMBDA,
                 p_rated_pu: float = P_RATED_PU):
        super().__init__()
        self.p_threshold = p_threshold
        self.lam = lam
        self.p_rated_pu = p_rated_pu

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        w = peak_weight(y_true, self.p_threshold, self.lam, self.p_rated_pu)
        return (w * (y_true - y_pred) ** 2).mean()


class AsymPeakAwareLoss(PeakAwareLoss):
    """非对称峰值感知损失 (piem_asym)。

    残差按符号加权: 高估 (ŷ > y, 实际缺电) 乘 OVER_PENALTY, 低估乘 UNDER_PENALTY。
    系数来自调度层 experiments/scheduling/config.py (结算口径), 不在此处复制常量。
    """

    def __init__(self, p_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD,
                 lam: float = PIEM_DEFAULT_PEAK_LAMBDA,
                 p_rated_pu: float = P_RATED_PU,
                 over_penalty: float = 1.0, under_penalty: float = 0.5):
        super().__init__(p_threshold, lam, p_rated_pu)
        self.over_penalty = over_penalty
        self.under_penalty = under_penalty

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        w = peak_weight(y_true, self.p_threshold, self.lam, self.p_rated_pu)
        c = torch.where(y_pred > y_true,
                        torch.full_like(y_true, self.over_penalty),
                        torch.full_like(y_true, self.under_penalty))
        return (w * c * (y_true - y_pred) ** 2).mean()


# ---------------------------------------------------------------------------
# H. 总损失 (论文 Eq. 15a)
# ---------------------------------------------------------------------------
class PIEMLoss(nn.Module):
    """L_total = L_peak(y, ŷ_proj) + λ_phy · L_phy(y_raw, P_cs) (论文 Eq. 15a)。

    λ_phy 默认 0.1: 论文未给出具体取值, 这里取与 L_peak (量级 ~1e-2 ~ 1e-1) 相当
    的小权重, 让物理约束起"引导"作用而不主导优化。属 [假设]。

    y_raw 必须是最终网络输出 (残差模式下已含 base), P_cs 形状 (B, H) 逐预测步展开。
    """

    def __init__(self, cfg: PIEMConfig, asymmetric: bool = False):
        super().__init__()
        self.cfg = cfg
        self.asymmetric = asymmetric
        if asymmetric:
            self.peak = AsymPeakAwareLoss(cfg.peak_threshold, cfg.peak_lambda,
                                          cfg.p_rated_pu, cfg.over_penalty,
                                          cfg.under_penalty)
        else:
            self.peak = PeakAwareLoss(cfg.peak_threshold, cfg.peak_lambda,
                                       cfg.p_rated_pu)
        self.lambda_phy = cfg.lambda_phy

    def forward(self, y_true: torch.Tensor, y_raw: torch.Tensor, p_cs) -> torch.Tensor:
        y_hat = project(y_raw, p_cs)          # 硬投影: 逐点可行
        l_peak = self.peak(y_true, y_hat)     # 峰值感知 (对称或非对称)
        l_phy = physical_loss(y_raw, p_cs, self.cfg.p_rated_pu)   # 软约束: 越界惩罚
        return l_peak + self.lambda_phy * l_phy

    def parts(self, y_true: torch.Tensor, y_raw: torch.Tensor, p_cs) -> dict:
        """返回各分项 (仅用于日志/调试)。"""
        y_hat = project(y_raw, p_cs)
        return {
            "peak": float(self.peak(y_true, y_hat)),
            "phy": float(physical_loss(y_raw, p_cs, self.cfg.p_rated_pu)),
        }
