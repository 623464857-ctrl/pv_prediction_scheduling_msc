"""
PIEM 模块单元测试 (pytest)。

覆盖论文口径的关键不变量:
    1. 夜间 (sinα ≤ 0) 时 P_cs ≡ 0, 投影后 ŷ ≡ 0;
    2. 白天下界 P_cs ∈ [0, 1] p.u., 且随温度升高单调不增;
    3. y_raw ∈ [0, P_cs] 时 L_phy ≡ 0;
    4. peak_weight(y = P_threshold) = 1 + λ (P_rated = 1.0 p.u.);
    5. 投影幂等 project(project(x)) == project(x);
    6. P_cs 按 (B, H) 逐预测步展开, 不是单步广播。

运行: python -m pytest experiments/prediction/test_piem.py -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.prediction import piem


# 2026-08-04 (夏末) 前后, 亳州: 日出 ~05:30, 日落 ~19:15 (本地时)
DAY_NOON = pd.Timestamp("2026-08-04 12:00")
DAY_MORNING = pd.Timestamp("2026-08-04 09:00")
NIGHT_NOON = pd.Timestamp("2026-08-04 01:00")


def _pcs(ts, ta=25.0, ghi=900.0, **kw):
    """单点的 P_cs (p.u.)。"""
    return piem.dynamic_envelope(np.array([ts]), ta, ghi, **kw)


# ---------------------------------------------------------------------------
# 1. 夜间行为
# ---------------------------------------------------------------------------
def test_night_solar_elevation_non_positive():
    for ts in (NIGHT_NOON, pd.Timestamp("2026-08-04 03:30"), pd.Timestamp("2026-08-04 23:00")):
        assert piem.solar_elevation(np.array([ts]))[0] <= 0


def test_night_p_cs_is_zero():
    assert _pcs(NIGHT_NOON, ta=25.0, ghi=0.0)[0] == 0.0
    assert _pcs(NIGHT_NOON, ta=25.0, ghi=900.0)[0] == 0.0  # 即使有辐照也强制为 0


def test_night_projection_zero():
    p_cs = torch.zeros(2, 4)
    y = torch.tensor([[-0.3, 0.0, 0.5, 0.9], [-1.0, 0.2, 0.4, 0.6]])
    out = piem.project(y, p_cs)
    assert torch.all(out == 0)


def test_night_sample_projected_to_zero():
    """夜间时间戳 + y_raw = 0.4 -> 投影后必为 0。"""
    ts = np.array([[NIGHT_NOON]])
    p_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([0.0]))
    out = piem.project(torch.tensor([[0.4]]), torch.as_tensor(p_cs, dtype=torch.float32))
    assert float(out[0, 0]) == 0.0


# ---------------------------------------------------------------------------
# 2. 白天包络范围与单调性
# ---------------------------------------------------------------------------
def test_daytime_p_cs_in_unit_range():
    for ts in (DAY_MORNING, DAY_NOON):
        for ta in (0.0, 25.0, 40.0):
            for ghi in (0.0, 300.0, 1000.0):
                v = _pcs(ts, ta=ta, ghi=ghi)[0]
                assert 0.0 <= v <= 1.0


def test_p_cs_monotone_decreasing_with_temperature():
    """T_a 从 0℃ 升到 40℃ 时 P_cs 单调不增 (组件温度升高 -> 出力下降)。"""
    temps = np.arange(0.0, 41.0, 5.0)
    vals = np.array([_pcs(DAY_NOON, ta=t, ghi=900.0)[0] for t in temps])
    assert np.all(np.diff(vals) <= 1e-12), vals
    assert vals[0] > vals[-1]


def test_p_cs_zero_when_ghi_zero_in_daytime():
    assert _pcs(DAY_NOON, ta=25.0, ghi=0.0)[0] == 0.0


def test_p_cs_shape_is_per_horizon_step():
    """P_cs 必须按 (B, H) 逐预测步展开, 而不是把单步值广播。

    clearsky 模式下几何量逐步变化 -> P_cs 逐步不同;
    ghi 模式下历史 GHI 逐步相同 (设计如此: 只截断夜间), 但形状仍是 (B, H)。
    """
    ts = np.array([[DAY_NOON + pd.Timedelta(minutes=15 * k) for k in range(4)]])
    p_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([900.0]),
                           irradiance="clearsky")
    assert p_cs.shape == (1, 4)
    # 中午附近 4 步的值各不相同 -> 说明是逐步计算的
    assert len(set(np.round(p_cs[0], 6))) == 4

    p_ghi = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([900.0]),
                            irradiance="ghi")
    assert p_ghi.shape == (1, 4)
    assert len(set(np.round(p_ghi[0], 6))) == 1   # 历史 GHI 沿预测步保持不变


# ---------------------------------------------------------------------------
# 3. 物理一致性损失
# ---------------------------------------------------------------------------
def test_physical_loss_zero_inside_envelope():
    p_cs = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
    y_raw = torch.tensor([[0.0, 0.25, 0.8, 1.0]])   # 恰在 [0, P_cs] 内
    assert float(piem.physical_loss(y_raw, p_cs)) == 0.0


def test_physical_loss_positive_outside_envelope():
    p_cs = torch.tensor([[0.5]])
    assert float(piem.physical_loss(torch.tensor([[0.6]]), p_cs)) > 0
    assert float(piem.physical_loss(torch.tensor([[-0.1]]), p_cs)) > 0
    assert torch.allclose(piem.physical_loss(torch.tensor([[0.6]]), p_cs),
                          torch.tensor(0.01))  # (0.6-0.5)^2


def test_physical_loss_scales_with_p_rated_squared():
    y = torch.tensor([[2.0]])
    p_cs = torch.tensor([[1.0]])
    assert float(piem.physical_loss(y, p_cs, p_rated_pu=1.0)) == pytest.approx(1.0)
    assert float(piem.physical_loss(y, p_cs, p_rated_pu=2.0)) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 4. 峰值感知权重
# ---------------------------------------------------------------------------
def test_peak_weight_at_threshold():
    lam = 1.5
    w = piem.peak_weight(torch.tensor([0.7]), p_threshold=0.7, lam=lam, p_rated_pu=1.0)
    assert float(w[0]) == pytest.approx(1.0 + lam)


def test_peak_weight_uses_p_rated_one():
    """若误用 P_rated = 390, 权重会退化成常数 1+λ, 这里守住 p.u. 口径。"""
    y = torch.tensor([0.0, 0.7, 1.0])
    w = piem.peak_weight(y, p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert float(w[0]) < float(w[1]) < float(w[2])
    assert float(w[1]) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 5. 投影幂等与形状
# ---------------------------------------------------------------------------
def test_projection_is_idempotent():
    p_cs = torch.tensor([[0.3, 0.6, 0.9, 1.0]])
    y = torch.tensor([[-0.2, 0.5, 0.95, 0.4]])
    once = piem.project(y, p_cs)
    twice = piem.project(once, p_cs)
    assert torch.allclose(once, twice)


def test_projection_keeps_values_inside_envelope():
    p_cs = torch.tensor([[0.3, 0.6, 0.9, 1.0]])
    y = torch.tensor([[-0.2, 0.5, 0.95, 0.4]])
    out = piem.project(y, p_cs)
    assert torch.all(out >= 0) and torch.all(out <= p_cs)


# ---------------------------------------------------------------------------
# 6. 辐照来源与因果性
# ---------------------------------------------------------------------------
def test_ghi_mode_uses_historical_ghi_constant_across_steps():
    ts = np.array([[DAY_MORNING + pd.Timedelta(minutes=15 * k) for k in range(3)]])
    p_ghi = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([800.0]),
                            irradiance="ghi")
    p_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([800.0]),
                           irradiance="clearsky")
    assert p_ghi.shape == p_cs.shape == (1, 3)
    # ghi 模式用历史值, 逐步相同(几何只影响夜间截断); clearsky 模式逐步不同
    assert len(set(np.round(p_ghi[0], 6))) <= len(set(np.round(p_cs[0], 6)))


def test_clearsky_irradiance_uses_haurwitz():
    ts = np.array([[DAY_NOON]])
    g = piem.haurwitz_ghi(piem.solar_elevation(ts))
    assert 900 < float(g.ravel()[0]) < 1100


def test_invalid_irradiance_mode_raises():
    with pytest.raises(ValueError):
        piem.build_p_cs(np.array([[DAY_NOON]]), np.array([25.0]), np.array([800.0]),
                        irradiance="nope")


# ---------------------------------------------------------------------------
# 7. 损失组合
# ---------------------------------------------------------------------------
def test_piem_loss_combines_peak_and_physical():
    cfg = piem.PIEMConfig()
    loss_fn = piem.PIEMLoss(cfg)
    y_true = torch.tensor([[0.5, 0.8]])
    y_raw = torch.tensor([[0.6, 1.4]])
    p_cs = torch.tensor([[0.5, 0.9]])
    total = loss_fn(y_true, y_raw, p_cs)
    y_proj = piem.project(y_raw, p_cs)
    expected = piem.PeakAwareLoss()(y_true, y_proj) + cfg.lambda_phy * piem.physical_loss(y_raw, p_cs)
    assert float(total) == pytest.approx(float(expected))


def test_asym_loss_weights_overestimate_more():
    cfg = piem.PIEMConfig(over_penalty=1.0, under_penalty=0.5)
    loss_fn = piem.PIEMLoss(cfg, asymmetric=True)
    y_true = torch.tensor([[0.5]])
    over = loss_fn(y_true, torch.tensor([[0.6]]), torch.tensor([[1.0]]))
    under = loss_fn(y_true, torch.tensor([[0.4]]), torch.tensor([[1.0]]))
    assert float(over) > float(under)


# ---------------------------------------------------------------------------
# 8. 配置对象往返
# ---------------------------------------------------------------------------
def test_config_roundtrip(tmp_path):
    cfg = piem.PIEMConfig(lambda_phy=0.2, peak_threshold=0.6, peak_lambda=2.0,
                          irradiance="clearsky")
    path = tmp_path / "x_piem.json"
    cfg.save(path, mode="piem", seed=42)
    back = piem.PIEMConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert back.lambda_phy == 0.2
    assert back.irradiance == "clearsky"
    assert back.extra["mode"] == "piem"
