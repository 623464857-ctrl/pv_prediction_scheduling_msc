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
       W(y) = 1 + λ · min(max((y - P_threshold)/(P_rated - P_threshold), 0), 1),
       对实测功率 y 加权 MSE, 抑制"均值回归 / 削峰"偏差。
       2026-11-21 修订: 权重由原来的指数形式 1 + λ·exp((y-P_thr)/P_rated)
       改为分段线性截顶形式 —— 阈值以下恒为 1, 满发 (y = P_rated) 处取 1 + λ。
       默认 P_threshold = 0.7·P_rated, λ = 1.5。

论文公式 ↔ 本文件实现的对应关系 (评审/复现时按此表核对):
    论文 Eq. 12 - 13  L_phy (物理一致性软约束)      -> physical_loss()
    论文 Eq. 14c      硬投影 ŷ = min(max(ŷ_raw,0),P_cs) -> project()
    论文 Eq. 16       L_peak = mean(W(y)·(y-ŷ)²)     -> PeakAwareLoss.forward()
    论文 Eq. 17       W(y) = 1 + λ·clip((y-P_thr)/(P_rated-P_thr),0,1) -> peak_weight()
    论文 Eq. 15a      L_total = L_peak + λ_phy·L_phy  -> PIEMLoss.forward()
    论文 Eq. 9a - 9d  动态物理上界 P_cs(t)            -> dynamic_envelope()/build_p_cs()
    论文 Eq. 10       组件温度 NOCT 模型               -> module_temperature()

四条不可动摇的设计要点 (实现时必须保持):
    (a) L_phy 作用在**未投影的原始输出** ŷ_raw 上 (给梯度), 硬投影作用在
        **最终输出** 上 (保证逐点可行), 两者互补;
    (b) 峰值权重 W(y) 由**实测值** y 决定, 不参与反向传播 (只当常数权重用);
    (c) 残差模式下, 物理约束 / 峰值损失作用在**最终输出** (base + Δ) 上,
        不是作用在增量 Δ 上 —— 本项目的残差基准由模型 forward 内部合成
        (见 models.CNN_BiLSTM.forward), 因此 loss 收到的 y_pred 已是 base+Δ;
    (d) 所有功率量统一用 p.u. 口径, P_rated ≡ 1.0。

量纲约定 (重要):
    本项目标签是 power_pu = power_kw / CAPACITY_KW, 因此本文件所有功率量都是 p.u.,
    P_rated ≡ 1.0 p.u. (= 390 kW)。论文里的 MW / kW 量纲一律换成 p.u.。
    P_rated 必须取 1.0: 若误写成 390, 峰值权重的归一化分母 (P_rated - P_thr)
    与 p.u. 的 y 量纲不一致, 权重会静默失效 (不会报错, 只是"看起来没效果");
    L_phy 的归一化同理。

因果性 (严格):
    P_cs(t) 只允许使用
      - 目标时刻的日历/几何量 (由 timestamp 确定性算出, 不是未来观测), 以及
      - 输入窗口内已有的 temperature_c (特征 7) 与 ghi_wm2 (特征 6) 的最后一帧。
    绝不使用目标时刻的真实 GHI。夜间 (太阳高度角 ≤ 0) 直接令 P_cs = 0。

逐步辐照 (多步预测的关键, 2026-11 审计发现并修复):
    旧实现把"窗口最后一帧的 GHI"沿预测步保持不变 (irradiance="ghi"), 在 H=4/16
    时该值已经过期, 晨间爬坡段包络系统性偏紧 —— 实测 (two_stage_sigma3 训练集):
        H=1  白天实测超 P_cs 的比例 1.5%   H=4  11.4%   H=16  34.2% (最大超出 0.68 p.u.)
    结果是 L_phy 惩罚本来正确的爬坡预测 (系统性低估), 且硬投影把正确的日出前预测
    削到错误的低值。现改为默认的 irradiance="ghi_cs" (晴空指数持续法):
        G_poa(t_k) = k · GHI_cs(t_k),  k = GHI_obs(last) / GHI_cs(last) ∈ [0, 1.2]
    GHI_cs 是 Haurwitz 晴空模型 (纯几何量), 只用窗口最后一帧的实测 GHI 做标定,
    因此既保留实测辐照的绝对水平, 又跟得上太阳几何决定的日变化形状。
    修复后同一口径下超界比例降到 1.5% (三个步长一致), L_peak 的不可约下界
    从 H=16 的 1.6e-2 降到 1e-6 量级。

参数中的 [假设] 标记:
    LAT / LON / TZ          站址位置 (需按实际电站核对)
    GAMMA_P                 组件功率温度系数 (需查组件手册)
    ETA_INV / ETA_DEG       逆变器效率 / 组件衰减 (需按实际设备核对)
    NOCT                    组件标称工作温度 (需查组件手册)
    LAMBDA_PHY              物理损失权重 (论文未给具体值, 取量级相当的小权重)
"""

from __future__ import annotations

import importlib.util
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

IRRADIANCE_MODES = ("ghi", "ghi_cs", "clearsky")

# 晴空指数持续法 (ghi_cs) 的两个保护阈值
CS_MIN_WM2 = 50.0        # 晴空辐照低于此值时晴空指数不可靠, 退化为纯晴空曲线
CLEAR_SKY_INDEX_MAX = 1.2   # 晴空指数 k 的上界 (防止个别异常观测放大包络)


# ---------------------------------------------------------------------------
# 调度层非对称考核系数的惰性读取
# ---------------------------------------------------------------------------
def load_penalty_weights() -> tuple[float, float]:
    """惰性读取调度层的 OVER_PENALTY / UNDER_PENALTY (结算口径)。

    用 importlib 直接按文件路径加载 experiments/scheduling/config.py, 这样
    即使将来 config.py 引入 pulp 等重依赖, 预测层也不会被连带拉起。
    常量不在预测层复制一份 —— 始终以调度层的口径为准。
    """
    cfg_path = Path(__file__).resolve().parents[1] / "scheduling" / "config.py"
    spec = importlib.util.spec_from_file_location("_sched_config_for_piem", cfg_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return float(module.OVER_PENALTY), float(module.UNDER_PENALTY)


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
    # 辐照来源: ghi (窗口内历史 GHI, 沿预测步不变) / ghi_cs (晴空指数持续法, 默认)
    #           / clearsky (Haurwitz 晴空模型)
    irradiance: str = PIEM_DEFAULT_IRRADIANCE
    # 回归目标是否裁剪到物理包络内 (min(y_true, P_cs)): 消除"不可达标签"造成的
    # L_phy 与 L_peak 梯度冲突。权重 W(y) 仍按实测值算, 论文口径不变。
    clip_target: bool = True
    # ---- 消融开关 (2026-11) ------------------------------------------------
    # use_physical = False: 整条物理一致性链路关闭 —— 不构造 P_cs、不做硬投影、
    #   不加 L_phy 软项、不裁剪回归目标。此时损失退化为"峰值感知加权的普通 MSE"。
    # use_peak_weight = False: W(y) ≡ 1 (退化为普通 MSE 的加权形式消失)。
    # 两个开关默认 True, 因此不改变任何既有模式的数值行为 (旧 *_piem.json 缺这两个
    # 字段时 from_dict 也会补成 True), 消融臂可以安全地与既有产物并列比较。
    use_physical: bool = True
    use_peak_weight: bool = True
    # 非对称权重 (piem_asym): None = 不在预测层写死, 运行时惰性读调度层 config.py
    over_penalty: float | None = None
    under_penalty: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def resolved_penalties(self) -> tuple[float, float]:
        """返回 (over_penalty, under_penalty); 未显式指定时惰性读取调度层常量。"""
        over, under = self.over_penalty, self.under_penalty
        if over is None or under is None:
            lo, lu = load_penalty_weights()
            over = lo if over is None else over
            under = lu if under is None else under
        return float(over), float(under)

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
        # 落盘时写入实际生效的非对称权重, 便于复现 (而不是留 None)
        over, under = self.resolved_penalties()
        data["over_penalty"], data["under_penalty"] = over, under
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


def _default_hist_ts(target_ts: np.ndarray) -> np.ndarray:
    """由目标时刻矩阵反推"输入窗口最后一帧"的时刻 (严格因果的关键量)。

    样本构造规则 (见 p5_train.target_timestamps): 窗口覆盖 df[i : i+L],
    首个目标时刻是 df[i+L], 窗口最后一帧是 df[i+L-1], 即首个目标时刻前 15 min。
    """
    ts = np.asarray(target_ts)
    if ts.ndim != 2 or ts.shape[1] == 0:
        raise ValueError(f"target_ts 必须是 (n, H) 形状, 得到 {ts.shape}")
    if ts.dtype == object:      # 允许传入 pd.Timestamp 组成的数组
        ts = ts.astype("datetime64[ns]")
    return ts[:, 0] - np.timedelta64(15, "m")


def build_p_cs(target_ts, ta_hist, ghi_hist, irradiance: str = "ghi",
               capacity_kw: float = CAPACITY_KW, gamma_p: float = GAMMA_P,
               eta_inv: float = ETA_INV, eta_deg: float = ETA_DEG,
               p_rated_pu: float = P_RATED_PU, noct: float = NOCT,
               lat: float = LAT, lon: float = LON, tz: int = TZ,
               hist_ts=None) -> np.ndarray:
    """按辐照来源构造 P_cs (p.u.), 训练与评估共用同一份实现。

    target_ts : (n, H) 目标时刻 (datetime64), 逐预测步展开
    ta_hist   : (n,)   环境温度 (℃), 来自输入窗口最后一帧 (反标准化)
    ghi_hist  : (n,)   GHI (W/m²), 来自输入窗口最后一帧 (反标准化)
    hist_ts   : (n,)   输入窗口最后一帧的时刻; 缺省时由 target_ts 反推 (首个目标 - 15 min)

    irradiance = "ghi"      : G_poa ≈ 窗口内历史 GHI, 沿预测步保持不变。
                              **已知缺陷**: 多步 (H=4/16) 时历史 GHI 已经"过期",
                              晨间爬坡段包络系统性偏紧, 会惩罚本来正确的预测。
    irradiance = "ghi_cs"   : 晴空指数持续法 (默认, 推荐)
                              G_poa(t_k) = k · GHI_cs(t_k),
                              k = GHI_obs(last) / GHI_cs(last) (晴空指数, 截断到 [0, 1.2]),
                              GHI_cs 为 Haurwitz 晴空模型 (纯几何量, 由时刻确定)。
                              这样包络既保留了"窗口内实测辐照"的绝对水平, 又跟上了
                              太阳几何决定的日变化形状, 多步也不会在爬坡段偏紧。
                              严格因果: 只用窗口最后一帧的实测 GHI + 目标时刻的几何量。
    irradiance = "clearsky": G_poa 由 Haurwitz 晴空模型在目标时刻算出 (纯几何量)。

    [假设] POA ≈ GHI (未做倾角/反射修正)。
    """
    if irradiance not in IRRADIANCE_MODES:
        raise ValueError(f"irradiance 只能是 {IRRADIANCE_MODES}, 得到 {irradiance!r}")
    target_ts = np.asarray(target_ts)
    sin_a = solar_elevation(target_ts, lat=lat, lon=lon, tz=tz)
    ghi_hist = np.asarray(ghi_hist, dtype=float)
    if irradiance == "ghi":
        # 窗口内历史值, 沿预测步保持不变
        g_poa = _broadcast(ghi_hist[:, None], sin_a.shape)
    elif irradiance == "ghi_cs":
        cs_steps = haurwitz_ghi(sin_a)                       # (n, H) 各预测步的晴空辐照
        hist_ts = _default_hist_ts(target_ts) if hist_ts is None else np.asarray(hist_ts)
        cs_last = haurwitz_ghi(solar_elevation(hist_ts, lat=lat, lon=lon, tz=tz))  # (n,)
        # 晴空指数 k: 晴空辐照太弱 (日出/日落附近) 时不可靠, 退化为 k = 1 (纯晴空)
        k = np.where(cs_last >= CS_MIN_WM2,
                     np.clip(ghi_hist / np.maximum(cs_last, 1e-6), 0.0, CLEAR_SKY_INDEX_MAX),
                     1.0)
        g_poa = _broadcast(k[:, None] * cs_steps, sin_a.shape)
    else:  # clearsky
        g_poa = haurwitz_ghi(sin_a)
    g_poa = np.where(sin_a > 0, g_poa, 0.0)
    return dynamic_envelope(target_ts,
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

    def build(self, target_ts, ta_hist, ghi_hist, hist_ts=None) -> np.ndarray:
        """构造 P_cs (p.u.), 形状与 target_ts 相同 (n, H)。

        hist_ts 是输入窗口最后一帧的时刻 (缺省时由 target_ts 反推)。
        """
        c = self.cfg
        return build_p_cs(target_ts, ta_hist, ghi_hist, irradiance=c.irradiance,
                          capacity_kw=c.capacity_kw, gamma_p=c.gamma_p,
                          eta_inv=c.eta_inv, eta_deg=c.eta_deg,
                          p_rated_pu=c.p_rated_pu, noct=c.noct,
                          lat=c.lat, lon=c.lon, tz=c.tz, hist_ts=hist_ts)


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
    """W(y) = 1 + λ · min( max( (y - P_threshold) / (P_rated - P_threshold), 0 ), 1 )

    分段线性"截顶"权重 (2026-11-21 修订, 替代原来的指数形式):
        - 阈值以下 (y ≤ P_threshold):  W ≡ 1        —— 低功率区间不加权, 与普通 MSE 一致
        - 阈值以上 (P_threshold < y < P_rated):  W 从 1 线性升到 1 + λ
        - 满发 (y ≥ P_rated):  W ≡ 1 + λ       —— 上限封顶, 超发样本不再额外加权

    默认参数: P_threshold = 0.7 · P_rated, λ = 1.5, P_rated = 1.0 p.u.
    (即 0.7 ↔ 273 kW, 满发权重 2.5)。

    y 是实测功率 (p.u.) —— 权重由真实值决定, 不是预测值, 因此不参与反向传播。
    p_rated_pu 必须为 1.0 (p.u. 口径): 若误用 390, 归一化分母 (390 - 0.7) 与
    分子 y (p.u.) 量纲不一致, 权重会被错误地压到 1 附近而静默失效。
    """
    span = float(p_rated_pu) - float(p_threshold)
    if span <= 0:  # 阈值 ≥ 额定: 退化为"是否超过阈值"的硬阶跃, 避免除零
        return 1.0 + lam * (y > p_threshold).to(y.dtype)
    ratio = torch.clamp((y - p_threshold) / span, min=0.0, max=1.0)
    return 1.0 + lam * ratio


class PeakAwareLoss(nn.Module):
    """L_peak = mean(W(y) · (y - ŷ)²) (论文 Eq. 16)。ŷ 应为投影后的预测。

    target 参数: 回归目标。缺省等于 y_true; 传入包络裁剪后的目标 y_eff 时,
    权重 W(y) 仍由**实测值** y_true 决定 (论文 Eq. 17 的口径不变)。
    """

    def __init__(self, p_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD,
                 lam: float = PIEM_DEFAULT_PEAK_LAMBDA,
                 p_rated_pu: float = P_RATED_PU,
                 use_peak_weight: bool = True):
        super().__init__()
        self.p_threshold = p_threshold
        self.lam = lam
        self.p_rated_pu = p_rated_pu
        # 消融开关: False 时 W(y) ≡ 1 (退化为普通 MSE)
        self.use_peak_weight = use_peak_weight

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor,
                target: torch.Tensor | None = None) -> torch.Tensor:
        tgt = y_true if target is None else target
        if self.use_peak_weight:
            w = peak_weight(y_true, self.p_threshold, self.lam, self.p_rated_pu)
        else:
            w = torch.ones_like(y_true)
        return (w * (tgt - y_pred) ** 2).mean()


class AsymPeakAwareLoss(PeakAwareLoss):
    """非对称峰值感知损失 (piem_asym)。

    残差按符号加权: 高估 (ŷ > y, 实际缺电) 乘 OVER_PENALTY, 低估乘 UNDER_PENALTY。
    系数来自调度层 experiments/scheduling/config.py (结算口径), 不在此处复制常量。
    """

    def __init__(self, p_threshold: float = PIEM_DEFAULT_PEAK_THRESHOLD,
                 lam: float = PIEM_DEFAULT_PEAK_LAMBDA,
                 p_rated_pu: float = P_RATED_PU,
                 over_penalty: float | None = None,
                 under_penalty: float | None = None,
                 use_peak_weight: bool = True):
        super().__init__(p_threshold, lam, p_rated_pu, use_peak_weight=use_peak_weight)
        # None 表示运行时从调度层 config.py 惰性读取 (预测层不复制常量)
        self.over_penalty = over_penalty
        self.under_penalty = under_penalty
        if over_penalty is None or under_penalty is None:
            lo, lu = load_penalty_weights()
            self.over_penalty = lo if over_penalty is None else over_penalty
            self.under_penalty = lu if under_penalty is None else under_penalty

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor,
                target: torch.Tensor | None = None) -> torch.Tensor:
        tgt = y_true if target is None else target
        # 与对称分支一致: use_peak_weight=False 时 W(y) ≡ 1 (退化为普通 MSE 的符号加权)
        if self.use_peak_weight:
            w = peak_weight(y_true, self.p_threshold, self.lam, self.p_rated_pu)
        else:
            w = torch.ones_like(y_true)
        # 偏差方向与**实测值**比较 (调度层结算口径: 申报 vs 实际), 不受目标裁剪影响
        c = torch.where(y_pred > y_true,
                        torch.full_like(y_true, self.over_penalty),
                        torch.full_like(y_true, self.under_penalty))
        return (w * c * (tgt - y_pred) ** 2).mean()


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
            # 非对称权重: 预测层不复制常量, 由调度层 config.py 惰性给出
            over, under = cfg.resolved_penalties()
            self.peak = AsymPeakAwareLoss(cfg.peak_threshold, cfg.peak_lambda,
                                          cfg.p_rated_pu, over, under,
                                          use_peak_weight=cfg.use_peak_weight)
        else:
            self.peak = PeakAwareLoss(cfg.peak_threshold, cfg.peak_lambda,
                                       cfg.p_rated_pu,
                                       use_peak_weight=cfg.use_peak_weight)
        self.lambda_phy = cfg.lambda_phy

    def forward(self, y_true: torch.Tensor, y_raw: torch.Tensor, p_cs) -> torch.Tensor:
        total, _ = self.forward_with_parts(y_true, y_raw, p_cs)
        return total

    def forward_with_parts(self, y_true: torch.Tensor, y_raw: torch.Tensor,
                           p_cs) -> tuple[torch.Tensor, dict]:
        """返回 (总损失, 各分项), 供训练日志写 history json。

        y_raw 必须是**未投影的最终输出** (残差模式下 = base + Δ):
          - L_peak 作用在 project(y_raw, P_cs) 上 (论文 Eq. 16)
          - L_phy  作用在 y_raw 本身 (未投影), 给越界梯度 (论文 Eq. 12 - 13)

        目标裁剪 (clip_target=True):
            实测值 y 可能略高于物理上界 P_cs (约 1.5% 的样本, 最多 ~0.05 p.u.)。
            由于投影后 ŷ ≤ P_cs, 把回归目标设成 y 会产生两个互相打架的梯度:
            L_phy 拉低 ŷ、L_peak 把 ŷ 往 P_cs 之外拉 —— 且该点的损失下界不可达。
            因此把回归目标裁到 y_eff = min(y_true, P_cs) (包络内可达),
            权重 W(y) 仍按实测值 y_true 计算 (论文 Eq. 17 口径不变)。
        """
        if self.cfg.use_physical:
            # 完整物理一致性: 硬投影 (逐点可行) + 目标裁剪 + L_phy 软约束
            p_cs_t = torch.as_tensor(p_cs, dtype=y_raw.dtype, device=y_raw.device)
            y_hat = project(y_raw, p_cs_t)             # 硬投影: 逐点可行
            y_target = y_true
            if self.cfg.clip_target:
                y_target = torch.clamp(y_true, min=0.0)
                y_target = torch.minimum(y_target, p_cs_t)
            l_peak = self.peak(y_true, y_hat, target=y_target)   # 峰值感知 (对称或非对称)
            l_phy = physical_loss(y_raw, p_cs_t, self.cfg.p_rated_pu)   # 软约束: 越界惩罚
            total = l_peak + self.lambda_phy * l_phy
        else:
            # 消融: 关闭整条物理一致性链路 —— 不投影、不裁剪目标、不加 L_phy
            l_peak = self.peak(y_true, y_raw, target=y_true)
            l_phy = torch.zeros((), dtype=y_raw.dtype, device=y_raw.device)
            total = l_peak
        parts = {
            "total": float(total.detach()),
            "peak": float(l_peak.detach()),
            "phy": float(l_phy.detach()),
        }
        return total, parts

    def parts(self, y_true: torch.Tensor, y_raw: torch.Tensor, p_cs) -> dict:
        """返回各分项 (仅用于日志/调试)。"""
        if not self.cfg.use_physical:
            return {
                "peak": float(self.peak(y_true, y_raw, target=y_true)),
                "phy": 0.0,
            }
        p_cs_t = torch.as_tensor(p_cs, dtype=y_raw.dtype, device=y_raw.device)
        y_hat = project(y_raw, p_cs_t)
        y_target = y_true
        if self.cfg.clip_target:
            y_target = torch.minimum(torch.clamp(y_true, min=0.0), p_cs_t)
        return {
            "peak": float(self.peak(y_true, y_hat, target=y_target)),
            "phy": float(physical_loss(y_raw, p_cs_t, self.cfg.p_rated_pu)),
        }


def compose_final(y_pred_raw: torch.Tensor, extra: dict | None = None) -> torch.Tensor:
    """把网络输出合成"最终输出" (残差模式: base + Δ)。

    extra (由训练循环传入) 可含:
        base            : (B, H) 残差基准, 可为 None
        y_pred_is_delta : bool, True 表示 y_pred_raw 是增量 Δ, 需要加上 base

    论文要点 (c): 物理约束与峰值损失作用在**最终输出**上, 不是作用在增量 Δ 上。
    非残差模式 (base 为 None) 时 y_pred_raw 本身就是最终输出, 原样返回。
    """
    if not extra:
        return y_pred_raw
    base = extra.get("base")
    if base is None or not extra.get("y_pred_is_delta", False):
        return y_pred_raw
    base = torch.as_tensor(base, dtype=y_pred_raw.dtype, device=y_pred_raw.device)
    if base.dim() == 1:
        base = base.unsqueeze(-1)
    return base + y_pred_raw
