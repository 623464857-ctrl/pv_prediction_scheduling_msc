"""
CNN-BiLSTM 光伏功率预测模型

    输入 (batch, L, 24) -> Conv1d x2 -> BiLSTM -> Linear -> 取最后时间步 -> 输出 (batch, H)

可选残差模式 (residual=True):
    网络输出的是相对"持续性基准"的增量, 最终预测 = 基准 + 增量。
    基准 = 输入窗口最后一步的实际功率 (特征 0 = power_pu_lag_0),
    与 p6_evaluate.py 里用于对比的 y_persist 是同一个量。
    残差模式下 loss 仍是绝对功率上的 MSE, 与直接预测在数学上等价:
        MSE(base + delta, y) == MSE(delta, y - base)
    区别在于网络只需学习增量, 收敛更快、对短步长 (H=1) 更稳。

    实测 (two_stage_sigma3 配置, Optuna 超参, 种子 42/43/44 集成, 测试集):
        H=1  直接预测 RMSE 0.04581 -> 残差 0.04246  (MSE 0.002099 -> 0.001803, R2 0.9603 -> 0.9659)
        H=4  直接预测 RMSE 0.07430 -> 残差 0.07332  (MSE 0.005520 -> 0.005376, R2 0.8952 -> 0.8979)
        H=16 直接预测 RMSE 0.09437 -> 残差 0.09627  (MSE 0.008906 -> 0.009267, R2 0.8300 -> 0.8231)
    即残差模式在 H=1 上收益明显 (RMSE 降 7.3%), H=4 略有提升,
    H=16 略差。原因是持续性基准在长步长上外推能力弱 (4 小时外的基准
    RMSE 已达 0.184), 残差反而把网络推向一个更差的起点。
    试过把基准换成"昨天同一时刻" (逐目标步不同, 长步长上基准本身更准,
    RMSE 0.152 vs 持续性 0.184), 但网络更难拟合, H=16 测试 RMSE 反而升到 0.126,
    因此仍保留持续性基准这一种。

查看每一层的 tensor 形状:
python -m experiments.prediction.models --horizon 1
python -m experiments.prediction.models --horizon 1 --residual
"""

import json
from pathlib import Path

import torch
import torch.nn as nn

# 残差基准所用的特征: 输入窗口最后一步的实测功率
BASE_FEATURE_NAME = "power_pu_lag_0"


def load_base_stats(sample_dir) -> tuple[float, float]:
    """读取残差基准需要的标准化参数 (特征 0 的训练集均值/标准差)。

    反标准化公式: 实际功率 = 标准化值 * x_std[0] + x_mean[0]
    """
    sp = json.loads((Path(sample_dir) / "scaler_params.json").read_text(encoding="utf-8"))
    cols = sp["feature_cols"]
    if cols[0] != BASE_FEATURE_NAME:
        raise ValueError(f"残差基准要求特征 0 为 {BASE_FEATURE_NAME}, 实际为 {cols[0]}")
    return float(sp["x_mean"][0]), float(sp["x_std"][0])


class CNN_BiLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        seq_len: int,
        horizon: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        cnn_channels: list[int] | tuple[int, ...] = (32, 64),
        kernel_size: int = 3,
        residual: bool = False,
        base_mean: float = 0.0,
        base_std: float = 1.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.horizon = horizon
        self.residual = residual

        # 残差基准的反标准化参数 (非持久 buffer: 不进 state_dict, 避免旧模型权重加载失败)
        self.register_buffer("base_mean", torch.tensor(float(base_mean)), persistent=False)
        self.register_buffer("base_std", torch.tensor(float(base_std)), persistent=False)

        # CNN: 每层 Conv1d -> BatchNorm -> ReLU -> Dropout, padding 保持时间长度不变
        cnn_layers = []
        in_ch = n_features
        for out_ch in cnn_channels:
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)

        # 双向 LSTM: 输出维度 hidden_size * 2
        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Linear(hidden_size * 2, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差基准: 输入窗口最后一步的实测功率 (特征 0, 已标准化 -> 反标准化回 p.u.)
        if self.residual:
            base = x[:, -1, 0] * self.base_std + self.base_mean   # (batch,)
            base = base.unsqueeze(-1).expand(-1, self.horizon)     # (batch, H) 逐步沿用同一基准
        x = self.cnn(x.permute(0, 2, 1))   # (batch, F, L) -> (batch, C, L)
        lstm_out, _ = self.lstm(x.permute(0, 2, 1))  # (batch, L, hidden*2)
        out = self.fc(lstm_out[:, -1, :])  # 最后一个时间步 -> (batch, H)
        return out + base if self.residual else out


def build_model(
    n_features: int,
    seq_len: int,
    horizon: int,
    params: dict,
    residual: bool = False,
    base_stats: tuple[float, float] | None = None,
) -> CNN_BiLSTM:
    """用超参数字典建模型 (lr / batch_size 是训练参数, 这里忽略)。

    residual=True 时启用显式残差: 输出 = 基准 + 增量, 基准是输入窗口最后一步的
    实测功率 (反标准化后)。base_stats = (均值, 标准差), 来自样本目录的
    scaler_params.json; 残差模式下必须提供。
    """
    arch = {k: v for k, v in params.items() if k not in ("lr", "batch_size")}
    if residual:
        if base_stats is None:
            raise ValueError("残差模式需要 base_stats (特征 0 的均值/标准差)")
        arch["residual"] = True
        arch["base_mean"], arch["base_std"] = base_stats
    return CNN_BiLSTM(n_features=n_features, seq_len=seq_len, horizon=horizon, **arch)


def trace_shapes(model: CNN_BiLSTM, x: torch.Tensor) -> None:
    """按 forward 的顺序逐层运行并打印 tensor 形状。"""
    def show(t, name):
        print(f"  {str(tuple(t.shape)):<16} {name}")

    model.eval()
    with torch.no_grad():
        show(x, "输入 (batch, L, 特征数)")
        x = x.permute(0, 2, 1)
        show(x, "permute -> (batch, 特征数, L)")
        for i, layer in enumerate(model.cnn):
            x = layer(x)
            show(x, f"cnn[{i}] {layer.__class__.__name__}")
        x = x.permute(0, 2, 1)
        show(x, "permute -> (batch, L, 通道数)")
        lstm_out, (h_n, _) = model.lstm(x)
        show(lstm_out, "BiLSTM 输出 (batch, L, hidden*2)")
        show(h_n, "  h_n (层数*2, batch, hidden)")
        out = model.fc(lstm_out[:, -1, :])
        show(out, "取最后时间步 + Linear -> (batch, H)")


if __name__ == "__main__":
    import argparse
    import json
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.common import load_params, sample_dir

    parser = argparse.ArgumentParser(description="打印 CNN-BiLSTM 每层 tensor 形状")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--residual", action="store_true", help="用显式残差模式建模型")
    args = parser.parse_args()

    d = sample_dir(args.horizon)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    params = load_params(args.horizon)
    base_stats = load_base_stats(d) if args.residual else None
    model = build_model(meta["n_features"], meta["lookback"], args.horizon, params,
                        residual=args.residual, base_stats=base_stats)
    print(f"H={args.horizon} L={meta['lookback']} 特征数={meta['n_features']} "
          f"残差={args.residual} 超参数={params}")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")
    print(model, "\n")
    x = torch.from_numpy(np.load(d / "X_test.npy", mmap_mode="r")[: args.batch].copy())
    trace_shapes(model, x)
