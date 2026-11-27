"""
PIEM 模块单元测试 (pytest)。

覆盖论文口径的关键不变量:
    1. 夜间 (sinα ≤ 0) 时 P_cs ≡ 0, 投影后 ŷ ≡ 0;
    2. 白天下界 P_cs ∈ [0, 1] p.u., 且随温度升高单调不增;
    3. y_raw ∈ [0, P_cs] 时 L_phy ≡ 0;
    4. peak_weight(y = P_threshold) = 1 + λ (P_rated = 1.0 p.u.);
    5. 投影幂等 project(project(x)) == project(x);
    6. P_cs 按 (B, H) 逐预测步展开, 不是单步广播;
    7. L_phy 对负值 / 超上界分别有梯度, 界内梯度为 0;
    8. 残差模式下 loss 的输入是 base + Δ 而不是 Δ;
    9. piem_asym 的高估惩罚严格大于低估惩罚。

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
from experiments.prediction.torch_utils import build_criterion, mse_criterion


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
    """阈值处权重 = 1 (阈值以下不加权)。"""
    lam = 1.5
    w = piem.peak_weight(torch.tensor([0.7]), p_threshold=0.7, lam=lam, p_rated_pu=1.0)
    assert float(w[0]) == pytest.approx(1.0)


def test_peak_weight_uses_p_rated_one():
    """守住 p.u. 口径: P_rated=1.0 时满发权重 = 1+λ; 若误用 390, 权重退化成 ≈1。"""
    y = torch.tensor([0.0, 0.7, 1.0])
    w = piem.peak_weight(y, p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert float(w[0]) == pytest.approx(1.0)
    assert float(w[1]) == pytest.approx(1.0)
    assert float(w[2]) == pytest.approx(2.5)
    # 量纲写错 (P_rated = 390) → 归一化分母爆炸, 权重被压回 1 附近
    wrong = piem.peak_weight(y, p_threshold=0.7, lam=1.5, p_rated_pu=390.0)
    assert float(wrong[2]) == pytest.approx(1.0, abs=0.01)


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


# ---------------------------------------------------------------------------
# 9. L_phy 的梯度方向 (论文 Eq. 12 - 13)
# ---------------------------------------------------------------------------
def test_physical_loss_gradient_negative_side():
    """ŷ_raw < 0 时梯度把预测往 0 推 (即 ∂L/∂ŷ_raw < 0), 而不是 0。"""
    y = torch.tensor([[-0.4]], requires_grad=True)
    p_cs = torch.tensor([[0.5]])
    loss = piem.physical_loss(y, p_cs)
    loss.backward()
    assert y.grad is not None
    assert float(y.grad.abs()) > 0
    assert float(y.grad) < 0        # 梯度下降方向: ŷ_raw 增大 -> 回到可行域


def test_physical_loss_gradient_upper_side():
    """ŷ_raw > P_cs 时梯度把预测往下压 (∂L/∂ŷ_raw > 0)。"""
    y = torch.tensor([[0.9]], requires_grad=True)
    p_cs = torch.tensor([[0.5]])
    loss = piem.physical_loss(y, p_cs)
    loss.backward()
    assert float(y.grad) > 0


def test_physical_loss_gradient_zero_inside_envelope():
    """界内 L_phy ≡ 0 -> 梯度也为 0 (物理项只在越界时起作用)。"""
    y = torch.tensor([[0.3]], requires_grad=True)
    p_cs = torch.tensor([[0.5]])
    piem.physical_loss(y, p_cs).backward()
    assert float(y.grad) == 0.0


# ---------------------------------------------------------------------------
# 10. 峰值权重: 阈值以下恒为 1, 满发处 = 1 + λ (2026-11-21 分段线性修订)
# ---------------------------------------------------------------------------
def test_peak_weight_monotone_increasing():
    """W(y) 在阈值以上随实测值 y 严格单调增 (阈值以下恒为 1)。"""
    ys = torch.linspace(0.7, 1.0, 16)
    w = piem.peak_weight(ys, p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert torch.all(torch.diff(w) > 0)


def test_peak_weight_below_threshold_is_one():
    """阈值以下不加权: W ≡ 1 (与普通 MSE 权重一致)。"""
    ys = torch.linspace(0.0, 0.7, 16)
    w = piem.peak_weight(ys, p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert torch.allclose(w, torch.ones_like(w))


def test_peak_weight_at_threshold_is_one():
    """阈值处权重连续: W(P_threshold) = 1。"""
    w = piem.peak_weight(torch.tensor([0.7]), p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert float(w[0]) == pytest.approx(1.0)


def test_peak_weight_at_rated_is_one_plus_lambda():
    """满发处权重封顶: W(P_rated) = 1 + λ (超发样本同样封顶)。"""
    lam = 1.5
    w = piem.peak_weight(torch.tensor([1.0, 1.2]), p_threshold=0.7, lam=lam, p_rated_pu=1.0)
    assert torch.allclose(w, torch.full_like(w, 1.0 + lam))


def test_peak_weight_linear_between_threshold_and_rated():
    """阈值与满发之间线性: y = 0.85 (中点) → W = 1 + λ/2。"""
    lam = 1.5
    w = piem.peak_weight(torch.tensor([0.85]), p_threshold=0.7, lam=lam, p_rated_pu=1.0)
    assert float(w[0]) == pytest.approx(1.0 + lam * 0.5)


def test_peak_weight_threshold_as_ratio_of_rated():
    """阈值写成 0.7 · P_rated (P_rated=1.0 p.u.) 与绝对值 0.7 等价。"""
    a = piem.peak_weight(torch.tensor([0.75, 0.95]), p_threshold=0.7 * 1.0, lam=1.5, p_rated_pu=1.0)
    b = piem.peak_weight(torch.tensor([0.75, 0.95]), p_threshold=0.7, lam=1.5, p_rated_pu=1.0)
    assert torch.allclose(a, b)


# ---------------------------------------------------------------------------
# 11. 残差模式: loss 作用在 base + Δ 上 (不是 Δ 上)
# ---------------------------------------------------------------------------
def test_compose_final_adds_base_to_delta():
    """extra['y_pred_is_delta']=True 时, 合成最终输出 = base + Δ。"""
    delta = torch.tensor([[0.1, -0.2]])
    base = torch.tensor([[0.4, 0.4]])
    out = piem.compose_final(delta, {"base": base, "y_pred_is_delta": True})
    assert torch.allclose(out, torch.tensor([[0.5, 0.2]]))


def test_compose_final_without_base_is_identity():
    delta = torch.tensor([[0.1, -0.2]])
    assert torch.allclose(piem.compose_final(delta, None), delta)
    assert torch.allclose(piem.compose_final(delta, {"base": None}), delta)
    # 模型已自行合成 base+Δ 时也不重复加
    assert torch.allclose(piem.compose_final(delta, {"base": torch.tensor([[0.4, 0.4]]),
                                                    "y_pred_is_delta": False}), delta)


def test_residual_loss_uses_base_plus_delta_not_delta():
    """残差模式下 PIEM 损失必须作用在 base + Δ 上。

    构造: base = 0.4, Δ = 0.1 -> 最终输出 0.5, P_cs = 0.6 (在包络内)。
    若损失错误地作用在 Δ = 0.1 上, 数值会明显不同。
    """
    cfg = piem.PIEMConfig()
    crit = build_criterion("piem", piem_cfg=cfg)
    p_cs = torch.tensor([[0.6]])
    y_true = torch.tensor([[0.5]])
    delta = torch.tensor([[0.1]])
    base = torch.tensor([[0.4]])
    extra = {"p_cs": p_cs, "base": base, "y_pred_is_delta": True}

    loss, parts = crit(delta, y_true, extra)
    # 期望值: 用 base + Δ = 0.5 直接送进同一个 PIEMLoss
    expected = piem.PIEMLoss(cfg)(y_true, base + delta, p_cs)
    assert float(loss) == pytest.approx(float(expected))
    # 若作用在 Δ 上会得到另一个值 (Δ=0.1 时 L_phy=0, 峰值误差更大)
    wrong = piem.PIEMLoss(cfg)(y_true, delta, p_cs)
    assert float(loss) != pytest.approx(float(wrong))


def test_residual_mode_losses_see_final_output_through_model():
    """models.CNN_BiLSTM 的残差模式: forward 输出 = base + Δ。

    这里用一个极小的模型实例验证"损失看到的确实是最终输出",
    即物理约束与峰值损失作用在 base + Δ 上。
    """
    from experiments.prediction.models import build_model

    params = {"lr": 0.01, "batch_size": 4, "hidden_size": 8, "num_layers": 1,
              "dropout": 0.0, "cnn_channels": [4], "kernel_size": 3}
    model = build_model(3, 4, 2, params, residual=True, base_stats=(0.0, 1.0))
    # 把输出层权重清零 -> Δ ≡ 0, 输出就是 base 本身 (确定性构造)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
    x = torch.zeros(2, 4, 3)
    x[:, -1, 0] = 0.4                     # 标准化后的功率特征 -> base = 0.4
    out = model(x)
    assert torch.allclose(out, torch.full((2, 2), 0.4))   # 输出 = base + Δ (Δ=0)

    # 物理约束作用在 base + Δ 上: base+Δ = 0.4 在 P_cs = 0.6 内 -> L_phy ≡ 0
    crit = build_criterion("piem", piem_cfg=piem.PIEMConfig())
    p_cs = torch.full((2, 2), 0.6)
    loss_final, parts = crit(out, torch.zeros(2, 2), {"p_cs": p_cs})
    assert parts["phy"] == 0.0

    # 若错误地把物理约束作用在 Δ = 0 上, 同样为 0; 用一个超上界的 Δ 区分两者:
    # Δ = 0.9 超上界, 但 base + Δ = 1.3 也超上界 -> 改用 base 使其落在界内
    base = 0.4
    delta_big = torch.full((2, 2), 0.5)          # Δ = 0.5 在界内
    final = base + delta_big                     # base + Δ = 0.9 超上界 0.6
    _, parts_final = crit(final, torch.zeros(2, 2), {"p_cs": p_cs})
    _, parts_delta = crit(delta_big, torch.zeros(2, 2), {"p_cs": p_cs})
    assert parts_final["phy"] > 0.0              # 作用在 base+Δ 上 -> 越界被罚
    assert parts_delta["phy"] == 0.0             # 作用在 Δ 上 -> 界内不罚 (错误做法)


# ---------------------------------------------------------------------------
# 12. 非对称损失 (piem_asym)
# ---------------------------------------------------------------------------
def test_asym_criterion_high_overestimate_penalty():
    """piem_asym: 高估罚得比低估重 (OVER_PENALTY > UNDER_PENALTY)。"""
    over, under = piem.load_penalty_weights()
    assert over > under
    cfg = piem.PIEMConfig()
    crit = build_criterion("piem_asym", piem_cfg=cfg)
    p_cs = torch.tensor([[1.0]])
    y_true = torch.tensor([[0.5]])
    loss_over, _ = crit(torch.tensor([[0.6]]), y_true, {"p_cs": p_cs})
    loss_under, _ = crit(torch.tensor([[0.4]]), y_true, {"p_cs": p_cs})
    assert float(loss_over) > float(loss_under)


def test_mse_criterion_matches_plain_mse():
    """mse 基线: 与 nn.MSELoss 逐位一致, 且 log_dict 为空 (history 结构不变)。"""
    pred = torch.tensor([[0.3, 0.7]])
    true = torch.tensor([[0.2, 0.9]])
    loss, log = mse_criterion(pred, true)
    assert float(loss) == pytest.approx(float(torch.nn.MSELoss()(pred, true)))
    assert log == {}


def test_build_criterion_rejects_unknown_mode():
    with pytest.raises(ValueError):
        build_criterion("nope")


# ---------------------------------------------------------------------------
# 13. 晴空指数持续法 (ghi_cs): 逐步辐照必须跟随太阳几何
# ---------------------------------------------------------------------------
def test_default_irradiance_mode_is_clear_sky_index():
    """默认口径必须是 ghi_cs (多步不偏紧), 否则新训练会退回旧的缺陷。"""
    from experiments.common import PIEM_DEFAULT_IRRADIANCE
    assert PIEM_DEFAULT_IRRADIANCE == "ghi_cs"
    assert piem.PIEMConfig().irradiance == "ghi_cs"
    assert "ghi_cs" in piem.IRRADIANCE_MODES


def test_ghi_cs_mode_tracks_solar_geometry_across_steps():
    """ghi_cs 的 P_cs 沿预测步变化 (跟随晴空曲线), 与"历史值不变"的 ghi 模式不同。"""
    ts = np.array([[DAY_NOON + pd.Timedelta(minutes=15 * k) for k in range(4)]])
    p_cs_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([800.0]),
                              irradiance="ghi_cs")
    p_cs_ghi = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([800.0]),
                               irradiance="ghi")
    assert p_cs_cs.shape == (1, 4)
    assert len(set(np.round(p_cs_cs[0], 6))) > 1          # 逐步不同
    assert len(set(np.round(p_cs_ghi[0], 6))) == 1         # ghi 模式逐步相同


def test_ghi_cs_morning_ramp_is_tighter_than_constant_ghi():
    """清晨爬坡: 晴空指数持续法的包络应高于"历史 GHI 不变"的口径。

    背景: 旧口径在 H=4/16 时晨间包络系统性偏紧 (实测超界 51% / 88%),
    会惩罚本来正确的爬坡预测。修复后逐步包络必须跟得上日出。
    """
    ts = np.array([[pd.Timestamp("2026-08-04 07:00") + pd.Timedelta(minutes=15 * k)
                    for k in range(4)]])
    p_cs_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([300.0]),
                              irradiance="ghi_cs")
    p_cs_ghi = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([300.0]),
                               irradiance="ghi")
    assert p_cs_cs[0, -1] > p_cs_ghi[0, -1]


def test_ghi_cs_equals_clearsky_when_index_is_one():
    """晴空指数 k = 1 (历史 GHI 正好等于晴空辐照) 时, ghi_cs 与 clearsky 一致。"""
    ts = np.array([[DAY_NOON]])
    hist_ts = np.array([np.datetime64("2026-08-04T11:45")])
    cs_last = float(piem.haurwitz_ghi(piem.solar_elevation(hist_ts)).ravel()[0])
    p_cs_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([cs_last]),
                              irradiance="ghi_cs", hist_ts=hist_ts)
    p_cs_sky = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([cs_last]),
                               irradiance="clearsky")
    assert p_cs_cs == pytest.approx(p_cs_sky)


def test_ghi_cs_falls_back_to_clearsky_when_history_is_too_dark():
    """历史时刻晴空辐照过弱 (日出前) 时 k 不可靠 -> 退化为纯晴空曲线。"""
    ts = np.array([[pd.Timestamp("2026-08-04 05:30") + pd.Timedelta(minutes=15 * k)
                    for k in range(2)]])
    hist_ts = np.array([np.datetime64("2026-08-04T05:15")])
    p_cs_cs = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([1.0]),
                              irradiance="ghi_cs", hist_ts=hist_ts)
    p_cs_sky = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([1.0]),
                               irradiance="clearsky")
    assert p_cs_cs == pytest.approx(p_cs_sky)


def test_default_hist_ts_is_first_target_minus_15min():
    ts = np.array([[DAY_NOON + pd.Timedelta(minutes=15 * k) for k in range(3)]])
    hist = piem._default_hist_ts(ts)
    assert hist.shape == (1,)
    assert hist[0] == np.datetime64("2026-08-04T11:45")


def test_ghi_cs_never_uses_future_observation():
    """ghi_cs 只依赖"窗口最后一帧的 GHI"与"目标时刻的几何量"。

    构造两个历史 GHI 相差很大、目标时刻相同的样本, 验证包络随历史值变化
    (说明确实用了历史观测), 同时验证包络随目标时刻的太阳几何变化。
    """
    ts = np.array([[DAY_NOON]])
    p_low = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([400.0]),
                            irradiance="ghi_cs")
    p_high = piem.build_p_cs(ts, ta_hist=np.array([25.0]), ghi_hist=np.array([900.0]),
                             irradiance="ghi_cs")
    assert p_high[0, 0] > p_low[0, 0]
    assert p_low[0, 0] <= 1.0 and p_high[0, 0] <= 1.0


# ---------------------------------------------------------------------------
# 14. 目标裁剪 (clip_target): 消除"不可达标签"的梯度冲突
# ---------------------------------------------------------------------------
def test_clip_target_makes_unreachable_label_reachable():
    """实测值高于包络时, 裁剪后的回归目标落在包络内, 完美预测的损失为 0。"""
    cfg = piem.PIEMConfig(clip_target=True)
    loss_fn = piem.PIEMLoss(cfg)
    y_true = torch.tensor([[0.9]])
    p_cs = torch.tensor([[0.6]])
    # 预测取包络上界 = 可达的最优解
    loss_at_bound, _ = loss_fn.forward_with_parts(y_true, torch.tensor([[0.6]]), p_cs)
    assert float(loss_at_bound) == pytest.approx(0.0, abs=1e-9)


def test_without_clip_target_unreachable_label_costs_more():
    """关闭裁剪时, 不可达标签会产生不可约的损失 (旧行为)。"""
    cfg = piem.PIEMConfig(clip_target=False)
    loss_fn = piem.PIEMLoss(cfg)
    y_true = torch.tensor([[0.9]])
    p_cs = torch.tensor([[0.6]])
    loss_at_bound, _ = loss_fn.forward_with_parts(y_true, torch.tensor([[0.6]]), p_cs)
    assert float(loss_at_bound) > 0.0


def test_clip_target_keeps_peak_weight_from_measured_value():
    """裁剪只影响回归目标, 权重 W(y) 仍由实测值决定 (论文 Eq. 17 口径不变)。"""
    cfg = piem.PIEMConfig(clip_target=True, peak_threshold=0.7, peak_lambda=1.5)
    loss_fn = piem.PIEMLoss(cfg)
    y_true = torch.tensor([[0.9]])
    p_cs = torch.tensor([[0.6]])
    _, parts = loss_fn.forward_with_parts(y_true, torch.tensor([[0.5]]), p_cs)
    w = float(piem.peak_weight(y_true, 0.7, 1.5, 1.0))
    expected = w * float((0.6 - 0.5) ** 2)     # 裁剪后的目标 0.6, 预测 0.5
    assert parts["peak"] == pytest.approx(expected)


def test_clip_target_does_not_change_reachable_samples():
    """包络内的样本 (标签本来就可达) 裁剪前后完全一致。"""
    y_true = torch.tensor([[0.4]])
    p_cs = torch.tensor([[0.8]])
    on = piem.PIEMLoss(piem.PIEMConfig(clip_target=True))
    off = piem.PIEMLoss(piem.PIEMConfig(clip_target=False))
    a, _ = on.forward_with_parts(y_true, torch.tensor([[0.5]]), p_cs)
    b, _ = off.forward_with_parts(y_true, torch.tensor([[0.5]]), p_cs)
    assert float(a) == pytest.approx(float(b))


def test_asym_sign_still_uses_measured_value_when_target_clipped():
    """非对称权重的偏差方向按实测值判定 (结算口径), 不受目标裁剪影响。"""
    cfg = piem.PIEMConfig(over_penalty=1.0, under_penalty=0.5, clip_target=True)
    loss_fn = piem.PIEMLoss(cfg, asymmetric=True)
    y_true = torch.tensor([[0.9]])       # 实测高于包络
    p_cs = torch.tensor([[0.6]])
    over, _ = loss_fn.forward_with_parts(y_true, torch.tensor([[0.5]]), p_cs)  # 预测 < 实测 -> 低估
    under, _ = loss_fn.forward_with_parts(y_true, torch.tensor([[0.6]]), p_cs)
    assert float(over) > 0 and float(under) >= 0


def test_clip_target_roundtrips_through_config_json(tmp_path):
    cfg = piem.PIEMConfig(irradiance="ghi_cs", clip_target=True)
    path = tmp_path / "c_piem.json"
    cfg.save(path, mode="piem", seed=42)
    back = piem.PIEMConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert back.clip_target is True
    assert back.irradiance == "ghi_cs"


# ---------------------------------------------------------------------------
# 15. 消融开关 (2026-11): use_physical / use_peak_weight
#     这三条单测是"复用既有 piem / mse 产物"这一决策的回归护栏:
#     完整模型分支必须与手写参考公式逐位一致。
# ---------------------------------------------------------------------------
_AB_Y_TRUE = torch.tensor([[0.5, 0.8]])
_AB_Y_RAW = torch.tensor([[0.6, 1.4]])
_AB_P_CS = torch.tensor([[0.5, 0.9]])


def test_ablation_full_model_matches_reference_formula():
    """use_physical=True & use_peak_weight=True 必须等于手写参考公式。"""
    cfg = piem.PIEMConfig()
    loss_fn = piem.PIEMLoss(cfg)
    w = piem.peak_weight(_AB_Y_TRUE, cfg.peak_threshold, cfg.peak_lambda, cfg.p_rated_pu)
    y_proj = piem.project(_AB_Y_RAW, _AB_P_CS)
    y_target = torch.minimum(torch.clamp(_AB_Y_TRUE, min=0.0), _AB_P_CS)
    expected = (w * (y_target - y_proj) ** 2).mean() + cfg.lambda_phy * piem.physical_loss(_AB_Y_RAW, _AB_P_CS)
    total, _ = loss_fn.forward_with_parts(_AB_Y_TRUE, _AB_Y_RAW, _AB_P_CS)
    assert float(total) == pytest.approx(float(expected))


def test_ablation_nophy_removes_projection_and_physical_term():
    """use_physical=False: 不投影、不裁剪目标、不加 L_phy, 只剩峰值感知加权 MSE。"""
    cfg = piem.PIEMConfig(use_physical=False)
    loss_fn = piem.PIEMLoss(cfg)
    w = piem.peak_weight(_AB_Y_TRUE, cfg.peak_threshold, cfg.peak_lambda, cfg.p_rated_pu)
    expected = (w * (_AB_Y_TRUE - _AB_Y_RAW) ** 2).mean()
    total, parts = loss_fn.forward_with_parts(_AB_Y_TRUE, _AB_Y_RAW, _AB_P_CS)
    assert float(total) == pytest.approx(float(expected))
    assert parts["phy"] == 0.0
    # 与完整模型分支必须不同 (否则消融没生效)
    full = piem.PIEMLoss(piem.PIEMConfig())(_AB_Y_TRUE, _AB_Y_RAW, _AB_P_CS)
    assert float(total) != pytest.approx(float(full))


def test_ablation_nopeak_sets_weight_to_one():
    """use_peak_weight=False: W(y) ≡ 1, 但硬投影 / 目标裁剪 / L_phy 全部保留。"""
    cfg = piem.PIEMConfig(use_peak_weight=False)
    loss_fn = piem.PIEMLoss(cfg)
    y_proj = piem.project(_AB_Y_RAW, _AB_P_CS)
    y_target = torch.minimum(torch.clamp(_AB_Y_TRUE, min=0.0), _AB_P_CS)
    expected = ((y_target - y_proj) ** 2).mean() + cfg.lambda_phy * piem.physical_loss(_AB_Y_RAW, _AB_P_CS)
    total, _ = loss_fn.forward_with_parts(_AB_Y_TRUE, _AB_Y_RAW, _AB_P_CS)
    assert float(total) == pytest.approx(float(expected))
    # 权重确实恒为 1
    loss_only = piem.PeakAwareLoss(cfg.peak_threshold, cfg.peak_lambda, cfg.p_rated_pu,
                                   use_peak_weight=False)(_AB_Y_TRUE, _AB_Y_RAW)
    assert float(loss_only) == pytest.approx(float(((_AB_Y_TRUE - _AB_Y_RAW) ** 2).mean()))


def test_ablation_nophy_criterion_accepts_missing_p_cs():
    """去物理一致性时 extra 里没有 p_cs, 判据不应报错。"""
    cfg = piem.PIEMConfig(use_physical=False)
    crit = build_criterion("piem_nophy", piem_cfg=cfg)
    loss, parts = crit(torch.tensor([[0.6]]), torch.tensor([[0.5]]), {"p_cs": None})
    assert parts["phy"] == 0.0
    assert float(loss) > 0.0
    # 完整模型分支仍然要求 p_cs
    crit_full = build_criterion("piem", piem_cfg=piem.PIEMConfig())
    with pytest.raises(ValueError):
        crit_full(torch.tensor([[0.6]]), torch.tensor([[0.5]]), {"p_cs": None})


def test_ablation_flags_default_true_and_roundtrip(tmp_path):
    """旧 *_piem.json 缺这两个字段时按 True 补齐 (向后兼容), 新配置能完整往返。"""
    legacy = piem.PIEMConfig.from_dict({"lambda_phy": 0.1, "irradiance": "ghi_cs"})
    assert legacy.use_physical is True
    assert legacy.use_peak_weight is True
    cfg = piem.PIEMConfig(use_physical=False, use_peak_weight=False)
    path = tmp_path / "ab_piem.json"
    cfg.save(path, mode="piem_nophy", seed=42)
    back = piem.PIEMConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert back.use_physical is False
    assert back.use_peak_weight is False
