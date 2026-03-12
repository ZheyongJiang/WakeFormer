import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
from torch_geometric.nn import GCNConv, GATConv, GATv2Conv
from torch_geometric.data import Data, Batch
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from aevalmetricsIA import index_of_agreement
import math
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, List
import warnings
from tqdm import tqdm
import time
import os
from WakeEffectVectorized import WakeEffectModel
from CrossAttentionCoupler import SpatioTemporalCrossAttention, GatedFusion

warnings.filterwarnings('ignore')
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']  # 设置字体优先级 SimHei（黑体）
plt.rcParams['axes.unicode_minus'] = False                                       # 解决负号显示异常
plt.rcParams.update({
    'xtick.direction': 'in',    # x轴刻度线的显示方向
    'ytick.direction': 'in',    # y轴刻度线的显示方向
    'axes.edgecolor': 'black',  # 坐标轴颜色
    'axes.linewidth': 1.0,      # 坐标轴线宽
})


# ===================== 配置类 =====================
@dataclass
class ModelConfig:
    """模型配置"""
    year: int = 2020   # 数据集年份
    # 数据参数
    seq_len: int = 20  # 输入序列长度（5小时, 15分钟间隔）
    pred_len: int = 4  # 预测长度（45分钟）

    # 特征参数
    num_turbine_features: int = 6  # Wspd, Wdir(sin/cos), Etmp, Itmp, Ndir(sin/cos), Pab, Patv   500-503行注释
    num_temporal_features: int = 6  # hour(sin/cos), dow(sin/cos), month(sin/cos)

    # 模型结构参数
    hidden_dim: int = 64
    num_gru_layers: int = 3
    num_gnn_layers: int = 3
    num_attention_layers: int = 1
    num_heads: int = 8
    dropout: float = 0.1

    # 图结构参数
    spatial_k: int = 8  # 空间图k近邻
    wake_threshold_angle: float = 15.0  # 尾流效应角度阈值
    wake_max_distance: float = 1200.0   # 尾流效应最大距离
    rotor_diameter: int = 82            # 风轮直径 (rotor_diameter): 影响尾流扩张范围
    hub_height: int = 70                # 轮毂高度 (hub_height): 影响湍流特性
    edge_dim: int = 1                   # 边特征维度，表示标量权重

    # 分位数回归参数
    quantiles: List[float] = None  # 预测的分位数列表   quantiles=[0.05, 0.25, 0.5, 0.75, 0.95]
    confidence_level: float = 0.9  # 置信水平（例如90%）

    # 训练参数
    batch_size: int = 128
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 设备参数
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 可视化参数
    plot_num_turbines: int = 6  # 可视化的涡轮机数量
    plot_num_steps: int = 144  # 可视化的时间步数

    model_name: str = f'{year}_proposed_quantile_model_({seq_len},{pred_len},{num_turbine_features})' \
                      f'({hidden_dim},{num_gru_layers},{num_gnn_layers},{num_attention_layers})'
    save_path: str = './train_file_pth/{}.pth'

    forecast_save_dir: str = "./result/forecasting result"
    forecast_file_prefix: str = f"{year}_proposed_quantile_model_({seq_len},{pred_len},{num_turbine_features})" \
                                f"({hidden_dim},{num_gru_layers},{num_gnn_layers},{num_attention_layers})"
    # origin_file_prefix: str = "original_test_output"

    def __post_init__(self):
        # 设置默认分位数
        if self.quantiles is None:
            alpha = 1 - self.confidence_level
            self.quantiles = [alpha / 2, 0.5, 1 - alpha / 2]  # 例如：[0.05, 0.5, 0.95]
        self.save_path = self.save_path.format(self.model_name)


# ===================== 分位数损失函数 =====================
class QuantileLoss(nn.Module):
    """分位数损失函数"""

    def __init__(self, quantiles, confidence_level, lambda_ws=0.05):
        super().__init__()
        self.quantiles = quantiles
        self.confidence_level = confidence_level
        self.lambda_ws = lambda_ws

    def forward(self, preds, target):
        """
        preds: [batch, num_nodes, pred_len, num_quantiles]
        target: [batch, num_nodes, pred_len]
        """
        ws_loss = IntervalMetrics.compute_winkler_score(target, preds[..., 0], preds[..., -1], 1-self.confidence_level)
        quantile_losses = []
        for i, q in enumerate(self.quantiles):
            errors = target - preds[..., i]
            loss = torch.max((q - 1) * errors, q * errors)
            quantile_losses.append(loss.mean())
        # return torch.mean(torch.stack(quantile_losses))
        return torch.mean(torch.stack(quantile_losses)) + self.lambda_ws * ws_loss


# ===================== 多任务分位数损失函数 =====================
class MultiTaskQuantileLoss(nn.Module):
    """多任务损失：单步 + 全步"""

    def __init__(self, quantiles, confidence_level, lambda_ws=0.05, alpha_single=0.4, alpha_multi=0.6):
        super().__init__()
        self.quantiles = quantiles
        self.confidence_level = confidence_level
        self.lambda_ws = lambda_ws
        self.alpha_single = alpha_single    # 单步权重
        self.alpha_multi = alpha_multi      # 多步权重

    def forward(self, preds, target):
        """
        preds: [batch, num_nodes, pred_len, num_quantiles]
        target: [batch, num_nodes, pred_len]
        """
        # 单步loss（第一步）
        single_step_loss = self._compute_step_loss(preds[:, :, 0, :], target[:, :, 0])

        # 全步平均loss
        multi_step_losses = []
        for t in range(preds.shape[2]):
            step_loss = self._compute_step_loss(preds[:, :, t, :], target[:, :, t])
            multi_step_losses.append(step_loss)
        multi_step_loss = torch.mean(torch.stack(multi_step_losses))

        # 组合
        total_loss = self.alpha_single * single_step_loss + self.alpha_multi * multi_step_loss

        return total_loss

    def _compute_step_loss(self, pred_step, target_step):
        """计算单个时间步的loss"""
        # 分位数loss
        quantile_losses = []
        for i, q in enumerate(self.quantiles):
            errors = target_step - pred_step[:, :, i]
            loss = torch.max((q - 1) * errors, q * errors)
            quantile_losses.append(loss.mean())

        q_loss = torch.mean(torch.stack(quantile_losses))

        # Winkler Score
        ws = IntervalMetrics.compute_winkler_score(
            target_step, pred_step[:, :, 0], pred_step[:, :, -1], 1 - self.confidence_level)

        return q_loss + self.lambda_ws * ws


# ===================== 区间评估指标 =====================
class IntervalMetrics:
    """区间预测评估指标"""

    @staticmethod
    def compute_picp(y_true, y_lower, y_upper):
        """预测区间覆盖率 (Prediction Interval Coverage Probability)"""
        coverage = np.mean((y_true >= y_lower) & (y_true <= y_upper))
        return coverage

    @staticmethod
    def compute_pinaw(y_lower, y_upper, y_range):
        """标准化平均区间宽度 (Prediction Interval Normalized Average Width)"""
        width = np.mean(y_upper - y_lower)
        return width / y_range

    @staticmethod
    def compute_cwc(y_true, y_lower, y_upper, y_range, confidence_level=0.9, eta=10):
        """覆盖宽度准则 (Coverage Width-based Criterion)"""
        picp = IntervalMetrics.compute_picp(y_true, y_lower, y_upper)
        pinaw = IntervalMetrics.compute_pinaw(y_lower, y_upper, y_range)

        # 惩罚项
        if picp < confidence_level:
            penalty = np.exp(eta * (confidence_level - picp))
        else:
            penalty = 0

        cwc = pinaw * (1 + penalty)
        return cwc

    @staticmethod
    def compute_winkler_score(y_true, y_lower, y_upper, alpha=0.1):
        """Winkler Score（越小越好）"""
        width = y_upper - y_lower
        penalty_lower = (2 / alpha) * (y_lower - y_true) * (y_true < y_lower)       # * F.relu(y_lower - y_true)
        penalty_upper = (2 / alpha) * (y_true - y_upper) * (y_true > y_upper)       # * F.relu(y_true - y_upper)
        score = width + penalty_lower + penalty_upper
        return score.mean()


# ===================== 特征工程 =====================
class FeatureEngineer:
    """特征工程类"""

    def __init__(self, turbine_coords, rotor_diameter=82, hub_height=70):
        self.turbine_coords = turbine_coords
        self.wake_model = WakeEffectModel(turbine_coords, rotor_diameter, hub_height)
        self.scaler = StandardScaler()

    def add_temporal_features(self, df):
        """添加时间特征"""
        df = df.copy()
        df['hour'] = df.index.hour
        df['dayofweek'] = df.index.dayofweek
        df['month'] = df.index.month
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        return df

    def angle_to_sincos(self, df, angle_cols):
        """将角度特征转换为sin/cos分量"""
        df = df.copy()
        for col in angle_cols:
            if col in df.columns:
                df[f'{col}_sin'] = np.sin(np.radians(df[col]))
                df[f'{col}_cos'] = np.cos(np.radians(df[col]))
        return df

    def compute_absolute_wind_direction(self, df, turbine_ids):
        """计算绝对风向"""
        df = df.copy()
        for tid in turbine_ids:
            wdir_col = f'{tid}_Wdir'
            ndir_col = f'{tid}_Ndir'
            if wdir_col in df.columns and ndir_col in df.columns:
                abs_dir = df[wdir_col] + df[ndir_col]
                abs_dir = ((abs_dir + 180) % 360) - 180
                df[f'{tid}_AbsWdir'] = abs_dir
        return df

    def build_spatial_graph(self, k=8):
        """构建基于物理距离的k-NN空间图  距离加权图（高斯核）"""
        coords = self.turbine_coords[['x', 'y']].values
        n = len(coords)

        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])

        edge_index = []
        edge_attr = []
        sigma = 500.0  # 高斯核带宽

        for i in range(n):
            neighbors = np.argsort(dist_matrix[i])[1:k + 1]
            for j in neighbors:
                edge_index.append([i, j])
                # edge_attr.append(1.0 / (dist_matrix[i, j] + 1e-6))
                # 高斯核权重
                weight = np.exp(-(dist_matrix[i, j] ** 2) / (2 * sigma ** 2))
                edge_attr.append([weight])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        return edge_index, edge_attr

    def build_wake_effect_graph(self, wind_directions, wind_speeds=None, max_distance=2000, wake_cone_angle=15,
                                min_wake_effect=0.05, use_multi_wake=True):
        """
        改进的尾流效应图构建方法

        参数:
            wind_directions: 风向数组
            wind_speeds: 风速数组 (用于估算推力系数，如果为None使用默认值10 m/s)
            max_distance: 最大影响距离
            min_wake_effect: 最小影响阈值
            use_multi_wake: 是否使用多重尾流叠加
        """
        n = len(self.turbine_coords)

        if wind_speeds is None:
            wind_speeds = np.full(n, 10.0)  # 默认风速10 m/s

        if use_multi_wake:
            return self.wake_model.build_multi_wake_graph(
                wind_directions, wind_speeds,
                max_distance=max_distance,
                wake_cone_angle=wake_cone_angle,
                min_wake_effect=min_wake_effect
            )
        else:
            return self.wake_model.build_dynamic_wake_graph(
                wind_directions, wind_speeds,
                max_distance=max_distance,
                wake_cone_angle=wake_cone_angle,
                min_wake_effect=min_wake_effect
            )


# ===================== 分位数回归主模型 =====================
class QuantileSpatioTemporalGNN(nn.Module):
    """基于分位数回归的时空图交叉注意力神经网络"""

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config
        num_features = config.num_turbine_features

        # 特征嵌入
        self.feature_embed = nn.Linear(num_features, config.hidden_dim)

        # GRU层
        self.gru = nn.GRU(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_gru_layers,
            batch_first=True,
            dropout=config.dropout if config.num_gru_layers > 1 else 0,
            bidirectional=False
        )

        # 图卷积层
        self.gnn_layers = nn.ModuleList([
            GATv2Conv(config.hidden_dim, config.hidden_dim // config.num_heads,
                      heads=config.num_heads, dropout=config.dropout, edge_dim=config.edge_dim)
            for _ in range(config.num_gnn_layers)
        ])

        # GNN层的层归一化
        self.gnn_norms = nn.ModuleList([
            nn.LayerNorm(config.hidden_dim)
            for _ in range(config.num_gnn_layers)
        ])

        # 交叉注意力层
        self.cross_attention_layers = nn.ModuleList([
            SpatioTemporalCrossAttention(config.hidden_dim, config.num_heads, config.dropout, d_ff=config.hidden_dim * 4)
            for _ in range(config.num_attention_layers)
        ])

        # 门控融合层
        self.gated_fusion = GatedFusion(config.hidden_dim, config.dropout)

        # 分位数预测头（为每个分位数创建独立的预测头）
        self.quantile_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim * 2, config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.pred_len)
            )
            for _ in range(len(config.quantiles))
        ])

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, edge_index, edge_attr=None):
        """
        x: [batch, num_nodes, seq_len, num_features]
        返回: [batch, num_nodes, pred_len, num_quantiles]
        """
        batch_size, num_nodes, seq_len, num_features = x.shape
        # print("edge_index.shape", edge_index.shape)
        # print("edge_attr.shape", edge_attr.shape)
        # 1. 特征嵌入
        x = x.reshape(batch_size * num_nodes, seq_len, num_features)
        x = self.feature_embed(x)       # [batch*nodes, seq_len, hidden_dim]

        # 2. GRU处理序列
        gru_out, _ = self.gru(x)        # gru_out: [batch*nodes, seq_len, hidden_dim]

        # 使用最后一个时间步的输出
        x_temporal = gru_out[:, -1, :]  # [batch*nodes, hidden_dim]

        # 时序聚合
        # x_temporal = gru_out.mean(dim=1)      # [batch*nodes, hidden_dim]

        # 3. 图注意力
        x_spatial = x_temporal  # 使用相同的初始特征
        for i, gnn in enumerate(self.gnn_layers):
            residual = x_spatial
            x_spatial = gnn(x_spatial, edge_index, edge_attr=edge_attr)
            x_spatial = self.dropout(x_spatial)
            x_spatial = self.gnn_norms[i](x_spatial + residual)     # [batch*nodes, hidden_dim]

        # 重塑为 [batch, num_nodes, hidden_dim]
        temporal_features = x_temporal.reshape(batch_size, num_nodes, self.config.hidden_dim)
        spatial_features = x_spatial.reshape(batch_size, num_nodes, self.config.hidden_dim)

        # 4. 时空交叉注意力（相互增强）
        for cross_attn in self.cross_attention_layers:
            temporal_features, spatial_features = cross_attn(temporal_features, spatial_features)

        # 5. 使用门控机制融合时空特征
        fused_features = self.gated_fusion(temporal_features, spatial_features)

        # 6. 分位数预测
        fused_features = fused_features.reshape(batch_size * num_nodes, self.config.hidden_dim)

        quantile_outputs = []
        for predictor in self.quantile_predictors:
            out = predictor(fused_features)  # [batch*nodes, pred_len]
            out = out.reshape(batch_size, num_nodes, self.config.pred_len)
            quantile_outputs.append(out)

        # 堆叠所有分位数预测 [batch, num_nodes, pred_len, num_quantiles]
        out = torch.stack(quantile_outputs, dim=-1)

        # 确保分位数单调性（较低分位数 <= 中位数 <= 较高分位数）
        out = self.enforce_monotonicity(out)

        return out

    def enforce_monotonicity(self, quantile_preds):
        """确保分位数预测的单调性"""
        # 对分位数维度排序
        quantile_preds, _ = torch.sort(quantile_preds, dim=-1)
        return quantile_preds


# ===================== 自定义 Collate 函数 =====================
def collate_fn(batch):
    """自定义collate函数处理可变大小的图"""
    x_list, y_list, edge_index_list, edge_attr_list = [], [], [], []

    for x, y, edge_index, edge_attr in batch:
        x_list.append(x)
        y_list.append(y)
        edge_index_list.append(edge_index)
        edge_attr_list.append(edge_attr)

    x_batch = torch.stack(x_list, dim=0)
    y_batch = torch.stack(y_list, dim=0)

    batch_size = len(batch)
    num_nodes = x_list[0].shape[0]

    edge_index_batch = []
    edge_attr_batch = []

    for i, (edge_index, edge_attr) in enumerate(zip(edge_index_list, edge_attr_list)):
        offset = i * num_nodes
        edge_index_offset = edge_index + offset
        edge_index_batch.append(edge_index_offset)
        edge_attr_batch.append(edge_attr)

    if len(edge_index_batch) > 0 and edge_index_batch[0].shape[1] > 0:
        edge_index_batch = torch.cat(edge_index_batch, dim=1)
        edge_attr_batch = torch.cat(edge_attr_batch, dim=0)
    else:
        edge_index_batch = torch.zeros((2, 0), dtype=torch.long)
        edge_attr_batch = torch.zeros((0, 1), dtype=torch.float)

    return x_batch, y_batch, edge_index_batch, edge_attr_batch


# ===================== 数据集类 =====================
class WindPowerDataset(torch.utils.data.Dataset):
    """风电数据集 - 性能优化版"""

    def __init__(self, df, turbine_ids, turbine_coords, fe, config: ModelConfig,
                 scaler_x=None, scaler_y=None, fit_scaler=True):
        self.turbine_ids = turbine_ids
        self.turbine_coords = turbine_coords
        self.fe = fe
        self.config = config
        self.num_turbines = len(turbine_ids)

        # 1. 预先构建所有列名
        self.feature_cols = []
        for tid in turbine_ids:
            self.feature_cols.extend([
                f'{tid}_Wspd',
                f'{tid}_Wdir_sin', f'{tid}_Wdir_cos',   # 相对风向
                f'{tid}_Etmp',
                f'{tid}_Itmp',
                f'{tid}_Ndir_sin', f'{tid}_Ndir_cos',   # 偏航角
                f'{tid}_Pab',
                # f'{tid}_Patv'  # 历史功率作为输入特征  这里要注释掉，不然下面会重复标准化，使target_cols在标准化基础上标准，就反标准不回去了
            ])

        self.target_cols = [f'{tid}_Patv' for tid in turbine_ids]
        # self.temporal_cols = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']
        self.abs_wdir_cols = [f'{tid}_AbsWdir' for tid in turbine_ids]
        self.wspd_cols = [f'{tid}_Wspd' for tid in turbine_ids]

        # 2. 数据归一化
        df_copy = df.copy()
        if fit_scaler:                              # MinMaxScaler()  StandardScaler()
            self.scaler_x = MinMaxScaler()          # fit(): 计算数据的均值和标准差 transform(): 使用计算的均值和标准差转换数据
            self.scaler_y = MinMaxScaler()          # fit_transform(): 同时执行 fit 和 transform
            df_copy[self.feature_cols] = self.scaler_x.fit_transform(df_copy[self.feature_cols])
            df_copy[self.target_cols] = self.scaler_y.fit_transform(df_copy[self.target_cols])
        else:
            self.scaler_x = scaler_x
            self.scaler_y = scaler_y
            df_copy[self.feature_cols] = self.scaler_x.transform(df_copy[self.feature_cols])
            df_copy[self.target_cols] = self.scaler_y.transform(df_copy[self.target_cols])

        # 3. **关键优化：预先转换为numpy数组并构建索引映射**
        # 为每个涡轮机构建特征列索引（用于提取节点特征）
        self.node_feature_indices = []
        for tid in turbine_ids:
            # 根据__getitem__中实际使用的特征顺序
            cols = [
                f'{tid}_Wspd',
                # f'{tid}_Wdir_sin',
                f'{tid}_Wdir_cos',
                # f'{tid}_Etmp',
                # f'{tid}_Itmp',
                f'{tid}_Ndir_sin',
                f'{tid}_Ndir_cos',
                f'{tid}_Pab',
                f'{tid}_Patv'
            ]
            indices = [df_copy.columns.get_loc(col) for col in cols]
            self.node_feature_indices.append(indices)

        # 获取绝对风向和风速的列索引
        self.abs_wdir_indices = [df_copy.columns.get_loc(col) for col in self.abs_wdir_cols]
        self.wspd_indices = [df_copy.columns.get_loc(col) for col in self.wspd_cols]

        # 获取目标值列索引
        self.target_indices = [df_copy.columns.get_loc(col) for col in self.target_cols]

        # 转换为numpy数组（一次性操作，避免每次访问DataFrame）
        self.data_array = df_copy.values.astype(np.float32)

        # 预先计算样本数量
        self.num_samples = len(df_copy) - config.seq_len - config.pred_len + 1

        # 4. 构建静态空间图（只构建一次）
        # self.edge_index_spatial, self.edge_attr_spatial = fe.build_spatial_graph(k=config.spatial_k)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 直接从numpy数组切片（比DataFrame快10倍以上）
        x_seq = self.data_array[idx:idx + self.config.seq_len]

        # 向量化构建节点特征矩阵    将多个涡轮机数组沿着新维度(axis=0)堆叠
        # x_seq shape: [seq_len, all_columns]
        # 目标 shape: [num_turbines, seq_len, num_features]
        x = np.stack([
            x_seq[:, indices]  # [seq_len, num_features]
            for indices in self.node_feature_indices
        ], axis=0)  # [num_turbines, seq_len, num_features]

        # 提取最后一个时间步的绝对风向和风速（用于构建尾流图）
        abs_wdirs = self.data_array[idx + self.config.seq_len - 1, self.abs_wdir_indices]   # [num_turbines]
        wspd = self.data_array[idx + self.config.seq_len - 1, self.wspd_indices]            # [num_turbines]

        # 提取目标值
        y_seq = self.data_array[
                idx + self.config.seq_len:idx + self.config.seq_len + self.config.pred_len
                ]
        y = y_seq[:, self.target_indices].T  # [num_turbines, pred_len]

        # 构建动态尾流图
        edge_index_wake, edge_attr_wake = self.fe.build_wake_effect_graph(
            wind_directions=abs_wdirs,
            wind_speeds=wspd,
            max_distance=self.config.wake_max_distance,
            wake_cone_angle=self.config.wake_threshold_angle,
            min_wake_effect=0.05,
            use_multi_wake=False                    # 使用多重尾流叠加   False  True
        )

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            edge_index_wake,            # shape: [2,num_edges]  [所有源节点]和[所有目标节点]
            edge_attr_wake              # shape: [num_edges,1]   每条边的权重
        )


# ===================== 训练函数 =====================
def train_epoch(model, loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    train_bar = tqdm(loader, desc="Training")
    for x, y, edge_index, edge_attr in train_bar:
        x = x.to(device)
        y = y.to(device)
        edge_index = edge_index.to(device)
        edge_attr = edge_attr.to(device)

        optimizer.zero_grad()
        out = model(x, edge_index, edge_attr)
        loss = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        train_bar.set_postfix({'loss': loss.item()})

    return total_loss / len(train_bar)


def evaluate(model, loader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, y, edge_index, edge_attr in tqdm(loader, desc="Evaluating"):
            x = x.to(device)
            y = y.to(device)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)

            out = model(x, edge_index, edge_attr)
            loss = criterion(out, y)
            total_loss += loss.item()

    return total_loss / len(loader)


def train_model(model, train_loader, val_loader, config: ModelConfig):
    """完整训练流程"""
    start_time = time.time()
    model = model.to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)
    # criterion = QuantileLoss(config.quantiles, config.confidence_level)
    # 使用多任务loss
    criterion = MultiTaskQuantileLoss(
        config.quantiles, config.confidence_level,
        alpha_single=0.4,  # 单步权重40%
        alpha_multi=0.6    # 多步权重60%
    )

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    print("开始训练分位数回归模型...""开始训练 - 多任务学习（单步+多步）")
    for epoch in range(config.num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, config.device)
        val_loss = evaluate(model, val_loader, criterion, config.device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.save_path)

        print(f'Epoch [{epoch + 1}/{config.num_epochs}], '
              f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

    process_time = time.time() - start_time
    print(f"Data processing took {process_time:.2f} seconds")
    print(f"\n训练完成! 最佳验证损失: {best_val_loss:.4f}")

    return model, train_losses, val_losses


# ===================== 测试和可视化 =====================
def test_and_visualize(model, test_loader, config: ModelConfig, turbine_ids, scaler_y):
    """在测试集上评估并可视化区间预测"""
    start_time = time.time()
    model.load_state_dict(torch.load(config.save_path))
    model.to(config.device)
    model.eval()

    all_preds = []
    all_targets = []

    print("\n在测试集上进行区间预测...")
    with torch.no_grad():
        for x, y, edge_index, edge_attr in tqdm(test_loader, desc="Testing"):
            x = x.to(config.device)
            edge_index = edge_index.to(config.device)
            edge_attr = edge_attr.to(config.device)

            pred = model(x, edge_index, edge_attr)

            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    process_time = time.time() - start_time
    print(f"Data processing took {process_time:.2f} seconds")
    # 合并所有batch
    all_preds = np.concatenate(all_preds, axis=0)  # [num_samples, num_nodes, pred_len, num_quantiles]
    all_targets = np.concatenate(all_targets, axis=0)  # [num_samples, num_nodes, pred_len]

    # 反标准化
    num_samples, num_nodes, pred_len, num_quantiles = all_preds.shape

    # 对每个分位数分别反标准化
    preds_denorm = np.zeros_like(all_preds)
    for q in range(num_quantiles):
        preds_q = all_preds[:, :, :, q].transpose(0, 2, 1).reshape(-1, num_nodes)
        preds_q_denorm = scaler_y.inverse_transform(preds_q)
        preds_denorm[:, :, :, q] = preds_q_denorm.reshape(num_samples, pred_len, num_nodes).transpose(0, 2, 1)

    # 反标准化真实值
    targets_transposed = all_targets.transpose(0, 2, 1)
    targets_flat = targets_transposed.reshape(-1, num_nodes)
    targets_denorm = scaler_y.inverse_transform(targets_flat)
    targets_original = targets_denorm.reshape(num_samples, pred_len, num_nodes).transpose(0, 2, 1)

    # 提取下界、中位数、上界
    lower_idx = 0
    median_idx = len(config.quantiles) // 2
    upper_idx = len(config.quantiles) - 1

    pred_lower = preds_denorm[:, :, :, lower_idx]
    pred_median = preds_denorm[:, :, :, median_idx]
    pred_upper = preds_denorm[:, :, :, upper_idx]

    # 计算区间评估指标
    print("\n=== 区间预测评估指标 ===")
    metrics = compute_interval_metrics(targets_original, pred_lower, pred_median, pred_upper, config)

    # 保存结果
    save_interval_data(pred_lower, pred_median, pred_upper, targets_original, config)
    print("区间预测结果已保存")

    # 可视化
    visualize_interval_predictions(pred_lower, pred_median, pred_upper, targets_original, turbine_ids, config)

    return preds_denorm, targets_original, metrics


def compute_interval_metrics(y_true, y_lower, y_median, y_upper, config):
    """计算区间预测指标"""
    B, C, T = y_true.shape
    alpha = 1 - config.confidence_level
    metrics = {}
    # 准备存放每涡轮每步的指标
    per_turbine = {
        'PICP': np.full((T, C), np.nan, dtype=float),
        'PINAW': np.full((T, C), np.nan, dtype=float),
        'CWC': np.full((T, C), np.nan, dtype=float),
        'Winkler': np.full((T, C), np.nan, dtype=float),
        'MAE_median': np.full((T, C), np.nan, dtype=float),
        'RMSE_median': np.full((T, C), np.nan, dtype=float),
        'IA_median': np.full((T, C), np.nan, dtype=float),
        'R2_median': np.full((T, C), np.nan, dtype=float),
    }

    # 每个预测步，所有涡轮合并的指标
    per_step_all = {
        'PICP': np.full(T, np.nan, dtype=float),
        'PINAW': np.full(T, np.nan, dtype=float),
        'CWC': np.full(T, np.nan, dtype=float),
        'Winkler': np.full(T, np.nan, dtype=float),
        'MAE_median': np.full(T, np.nan, dtype=float),
        'RMSE_median': np.full(T, np.nan, dtype=float),
        'IA_median': np.full(T, np.nan, dtype=float),
        'R2_median': np.full(T, np.nan, dtype=float),
    }

    print("\n=== 各预测步长指标 ===")
    for t in range(T):
        for c in range(C):
            # 单涡轮单步：数组长度为 B
            y_true_c_t = y_true[:, c, :t + 1]
            y_lower_c_t = y_lower[:, c, :t + 1]
            y_upper_c_t = y_upper[:, c, :t + 1]
            y_median_c_t = y_median[:, c, :t + 1]

            # 计算区间指标（使用 IntervalMetrics 的接口）
            per_turbine['PICP'][t, c] = IntervalMetrics.compute_picp(y_true_c_t, y_lower_c_t, y_upper_c_t)
            per_turbine['PINAW'][t, c] = IntervalMetrics.compute_pinaw(y_lower_c_t, y_upper_c_t, y_true.max() - y_true.min())
            per_turbine['CWC'][t, c] = IntervalMetrics.compute_cwc(y_true_c_t, y_lower_c_t, y_upper_c_t, y_true.max() - y_true.min(), config.confidence_level)
            per_turbine['Winkler'][t, c] = IntervalMetrics.compute_winkler_score(y_true_c_t, y_lower_c_t, y_upper_c_t, alpha)
            per_turbine['MAE_median'][t, c] = mean_absolute_error(y_true_c_t, y_median_c_t)
            per_turbine['RMSE_median'][t, c] = np.sqrt(mean_squared_error(y_true_c_t, y_median_c_t))
            per_turbine['IA_median'][t, c] = index_of_agreement(y_true_c_t, y_median_c_t)
            per_turbine['R2_median'][t, c] = r2_score(y_true_c_t, y_median_c_t)

        y_true_t = y_true[:, :, :t + 1]
        y_lower_t = y_lower[:, :, :t + 1]
        y_upper_t = y_upper[:, :, :t + 1]
        y_median_t = y_median[:, :, :t + 1]

        per_step_all['PICP'][t] = IntervalMetrics.compute_picp(y_true_t, y_lower_t, y_upper_t)
        per_step_all['PINAW'][t] = IntervalMetrics.compute_pinaw(y_lower_t, y_upper_t, y_true.max() - y_true.min())
        per_step_all['CWC'][t] = IntervalMetrics.compute_cwc(y_true_t, y_lower_t, y_upper_t, y_true.max() - y_true.min(), config.confidence_level)
        per_step_all['Winkler'][t] = IntervalMetrics.compute_winkler_score(y_true_t, y_lower_t, y_upper_t, alpha)
        per_step_all['MAE_median'][t] = mean_absolute_error(y_true_t.flatten(), y_median_t.flatten())
        per_step_all['RMSE_median'][t] = np.sqrt(mean_squared_error(y_true_t.flatten(), y_median_t.flatten()))
        per_step_all['IA_median'][t] = index_of_agreement(y_true_t.flatten(), y_median_t.flatten())
        per_step_all['R2_median'][t] = r2_score(y_true_t.flatten(), y_median_t.flatten())

    metrics['per_step_per_turbine'] = per_turbine
    metrics['per_step_all_turbines'] = per_step_all

    # 可打印总结信息（可选）
    print("=== 区间预测指标（各涡轮 & 各时间） ===")
    print(f"PICP: {np.round(per_turbine['PICP'], 4)}")
    print(f"PINAW: {np.round(per_turbine['PINAW'], 4)}")
    print(f"CWC: {np.round(per_turbine['CWC'], 4)}")
    print(f"Winkler: {np.round(per_turbine['Winkler'], 4)}")
    print(f"RMSE: {np.round(per_turbine['RMSE_median'], 4)}")
    print(f"MAE: {np.round(per_turbine['MAE_median'], 4)}")
    print(f"IA: {np.round(per_turbine['IA_median'], 4)}")
    print(f"R2: {np.round(per_turbine['R2_median'], 4)}")

    # 简要打印每步总体指标（可按需注释）
    print("\n=== 各预测步（合并所有涡轮）指标 ===")
    print(f"PICP: {np.round(per_step_all['PICP'], 4)}")
    print(f"PINAW: {np.round(per_step_all['PINAW'], 4)}")
    print(f"CWC: {np.round(per_step_all['CWC'], 4)}")
    print(f"Winkler: {np.round(per_step_all['Winkler'], 4)}")
    print(f"RMSE: {np.round(per_step_all['RMSE_median'], 4)}")
    print(f"MAE: {np.round(per_step_all['MAE_median'], 4)}")
    print(f"IA: {np.round(per_step_all['IA_median'], 4)}")
    print(f"R2: {np.round(per_step_all['R2_median'], 4)}")

    return metrics


def save_interval_data(y_lower, y_median, y_upper, y_true, config):
    """保存区间预测结果"""
    save_dir = config.forecast_save_dir
    os.makedirs(save_dir, exist_ok=True)

    B, C, T = y_true.shape

    for t in range(T):
        data = {}
        for c in range(C):
            data[f'true_var{c + 1}'] = y_true[:, c, t]
            data[f'lower_var{c + 1}'] = y_lower[:, c, t]
            data[f'median_var{c + 1}'] = y_median[:, c, t]
            data[f'upper_var{c + 1}'] = y_upper[:, c, t]

        df = pd.DataFrame(data)
        file_name = f'{config.forecast_file_prefix}_step{t + 1}.csv'
        df.to_csv(os.path.join(save_dir, file_name), index=True)


def visualize_interval_predictions(pred_lower, pred_median, pred_upper, targets, turbine_ids, config):
    """可视化区间预测结果"""
    num_turbines_to_plot = min(config.plot_num_turbines, len(turbine_ids))
    num_steps_to_plot = min(config.plot_num_steps, pred_lower.shape[0])

    turbine_indices = np.linspace(0, len(turbine_ids) - 1, num_turbines_to_plot, dtype=int)

    # ========== 1. 时间序列区间图 ==========
    fig, axes = plt.subplots(num_turbines_to_plot, 1, figsize=(15, 4 * num_turbines_to_plot))
    if num_turbines_to_plot == 1:
        axes = [axes]

    for idx, turbine_idx in enumerate(turbine_indices):
        ax = axes[idx]

        # 选择要展示的预测步（horizon），仍然只显示三条以免太密
        step_indices = [0, config.pred_len // 2, config.pred_len - 1]
        colors = ['lightblue', 'lightgreen', 'lightcoral']

        for step_idx, color in zip(step_indices, colors):
            if step_idx >= config.pred_len:
                continue

            # 可用点数（避免越界）
            avail = max(0, num_steps_to_plot - step_idx)
            if avail == 0:
                continue

            # x 坐标要平移 step_idx 单位：origin i -> real time i + step_idx
            xs = np.arange(avail) + step_idx

            lower = pred_lower[:avail, turbine_idx, step_idx]
            upper = pred_upper[:avail, turbine_idx, step_idx]
            median = pred_median[:avail, turbine_idx, step_idx]

            ax.fill_between(xs, lower, upper, alpha=0.3, color=color,
                            label=f'{(step_idx + 1) * 15}min 预测区间' if idx == 0 else None)
            ax.plot(xs, median, '--', linewidth=1, color=color,
                    label=f'{(step_idx + 1) * 15}min 中位数' if idx == 0 else None)

        # 为对比，绘制 origin 对应的 step=0 的真实值黑线（不平移）
        xs_full = np.arange(min(num_steps_to_plot, targets.shape[0]))
        ax.plot(xs_full, targets[:len(xs_full), turbine_idx, 0], 'k-', linewidth=1.5, label='真实值 (h=1)', alpha=0.9)

        ax.set_title(f'涡轮机 {turbine_ids[turbine_idx]} - 区间预测 (已按 horizon 平移)', fontsize=12)
        ax.set_xlabel('时间步 (15分钟)', fontsize=10)
        ax.set_ylabel('功率 (MW)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./picture/interval_predictions_timeseries.tif', dpi=300, bbox_inches='tight')
    print("\n区间预测时间序列图已保存")
    plt.close()

    # ========== 2. 区间覆盖可视化（单个涡轮机详细展示）==========
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    selected_turbines = turbine_indices[:min(4, len(turbine_indices))]

    for plot_idx, turbine_idx in enumerate(selected_turbines):
        ax = axes[plot_idx]

        # 选择一个时间窗口详细展示
        window_size = min(100, num_steps_to_plot)
        time_steps = np.arange(window_size)

        # 使用第一个预测步长
        step = 0
        lower = pred_lower[:window_size, turbine_idx, step]
        upper = pred_upper[:window_size, turbine_idx, step]
        median = pred_median[:window_size, turbine_idx, step]
        target = targets[:window_size, turbine_idx, step]

        # 绘制预测区间
        ax.fill_between(time_steps, lower, upper, alpha=0.3, color='skyblue', label=f'{int(config.confidence_level * 100)}%预测区间')
        ax.plot(time_steps, median, 'b-', linewidth=2, label='中位数预测')
        ax.plot(time_steps, target, 'r-', linewidth=1.5, label='真实值', alpha=0.7)

        # 标记区间外的点
        outside = (target < lower) | (target > upper)
        if outside.any():
            ax.scatter(time_steps[outside], target[outside], color='red', s=50, zorder=5, label='超出区间')

        ax.set_title(f'涡轮机 {turbine_ids[turbine_idx]} - 详细区间覆盖', fontsize=11)
        ax.set_xlabel('时间步', fontsize=10)
        ax.set_ylabel('功率 (MW)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./picture/interval_coverage_detail.tif', dpi=300, bbox_inches='tight')
    print("区间覆盖详细图已保存")
    plt.close()

    # ========== 3. 区间宽度分析 ==========
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 3.1 区间宽度分布
    ax = axes[0]
    interval_width = (pred_upper - pred_lower).flatten()
    ax.hist(interval_width, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    ax.axvline(interval_width.mean(), color='red', linestyle='--', linewidth=2, label=f'平均宽度: {interval_width.mean():.2f} MW')
    ax.set_xlabel('区间宽度 (MW)', fontsize=11)
    ax.set_ylabel('频数', fontsize=11)
    ax.set_title('预测区间宽度分布', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 3.2 不同预测步长的区间宽度
    ax = axes[1]
    widths_per_step = []
    for t in range(config.pred_len):
        width = (pred_upper[:, :, t] - pred_lower[:, :, t]).mean()
        widths_per_step.append(width)

    time_minutes = np.arange(1, config.pred_len + 1) * 15
    ax.plot(time_minutes, widths_per_step, marker='o', linewidth=2, markersize=8, color='steelblue')
    ax.set_xlabel('预测时长 (分钟)', fontsize=11)
    ax.set_ylabel('平均区间宽度 (MW)', fontsize=11)
    ax.set_title('预测区间宽度随时间变化', fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./picture/interval_width_analysis.tif', dpi=300, bbox_inches='tight')
    print("区间宽度分析图已保存")
    plt.close()

    # ========== 4. 指标随预测步长变化 ==========
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    picp_per_step = []
    pinaw_per_step = []
    mae_per_step = []
    rmse_per_step = []

    for t in range(config.pred_len):
        y_true_t = targets[:, :, :t + 1]
        y_lower_t = pred_lower[:, :, :t + 1]
        y_upper_t = pred_upper[:, :, :t + 1]
        y_median_t = pred_median[:, :, :t + 1]

        picp_per_step.append(IntervalMetrics.compute_picp(y_true_t, y_lower_t, y_upper_t))
        pinaw_per_step.append(IntervalMetrics.compute_pinaw(y_lower_t, y_upper_t, targets.max() - targets.min()))
        mae_per_step.append(mean_absolute_error(y_true_t.flatten(), y_median_t.flatten()))
        rmse_per_step.append(np.sqrt(mean_squared_error(y_true_t.flatten(), y_median_t.flatten())))

    time_minutes = np.arange(1, config.pred_len + 1) * 15

    # PICP
    axes[0, 0].plot(time_minutes, picp_per_step, marker='o', linewidth=2, markersize=8, color='green')
    axes[0, 0].axhline(config.confidence_level, color='red', linestyle='--', label=f'目标覆盖率 {config.confidence_level:.0%}')
    axes[0, 0].set_xlabel('预测时长 (分钟)')
    axes[0, 0].set_ylabel('PICP')
    axes[0, 0].set_title('预测区间覆盖率')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # PINAW
    axes[0, 1].plot(time_minutes, pinaw_per_step, marker='s', linewidth=2, markersize=8, color='orange')
    axes[0, 1].set_xlabel('预测时长 (分钟)')
    axes[0, 1].set_ylabel('PINAW')
    axes[0, 1].set_title('标准化平均区间宽度')
    axes[0, 1].grid(True, alpha=0.3)

    # MAE
    axes[1, 0].plot(time_minutes, mae_per_step, marker='^', linewidth=2, markersize=8, color='blue')
    axes[1, 0].set_xlabel('预测时长 (分钟)')
    axes[1, 0].set_ylabel('MAE (MW)')
    axes[1, 0].set_title('中位数预测MAE')
    axes[1, 0].grid(True, alpha=0.3)

    # RMSE
    axes[1, 1].plot(time_minutes, rmse_per_step, marker='d', linewidth=2, markersize=8, color='red')
    axes[1, 1].set_xlabel('预测时长 (分钟)')
    axes[1, 1].set_ylabel('RMSE (MW)')
    axes[1, 1].set_title('中位数预测RMSE')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./picture/metrics_vs_horizon.tif', dpi=300, bbox_inches='tight')
    print("指标随预测步长变化图已保存")
    plt.close()

    # ========== 1. 时间序列对比图 - 按预测步长分别绘制 ==========
    fig, axes = plt.subplots(num_turbines_to_plot, config.pred_len, figsize=(5 * config.pred_len, 3 * num_turbines_to_plot))

    # 处理单行或单列的情况
    if num_turbines_to_plot == 1 and config.pred_len == 1:
        axes = np.array([[axes]])
    elif num_turbines_to_plot == 1:
        axes = axes.reshape(1, -1)
    elif config.pred_len == 1:
        axes = axes.reshape(-1, 1)

    for turbine_idx_pos, turbine_idx in enumerate(turbine_indices):
        for step in range(config.pred_len):
            ax = axes[turbine_idx_pos, step]

            # 提取该预测步长的数据
            pred_series = pred_median[:num_steps_to_plot, turbine_idx, step]
            target_series = targets[:num_steps_to_plot, turbine_idx, step]

            time_steps = np.arange(len(pred_series))

            ax.plot(time_steps, target_series, label='真实值', alpha=0.7, linewidth=1.5)
            ax.plot(time_steps, pred_series, label='预测值', alpha=0.7, linewidth=1.5)

            # 标题显示涡轮机和预测步长
            step_minutes = (step + 1) * 15
            ax.set_title(f'涡轮机 {turbine_ids[turbine_idx]} - {step_minutes}分钟预测')
            ax.set_xlabel('时间步 (15分钟)')
            ax.set_ylabel('功率 (MW)')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./picture/predictions_timeseries_by_step.tif', dpi=300, bbox_inches='tight')
    print("\n按预测步长分别绘制的时间序列图已保存: predictions_timeseries_by_step.tif")
    plt.close()

    # ========== 2. 散点图 - 不同预测步长用不同颜色，远期在底层 ==========
    fig, axes = plt.subplots(1, num_turbines_to_plot, figsize=(5 * num_turbines_to_plot, 5))
    if num_turbines_to_plot == 1:
        axes = [axes]

    # 使用渐变色谱：从深色（近期）到浅色（远期）
    colors = plt.cm.viridis(np.linspace(0, 0.9, config.pred_len))

    for turbine_idx_pos, turbine_idx in enumerate(turbine_indices):
        ax = axes[turbine_idx_pos]

        # 从最远的预测步长开始绘制（放在底层）
        for step in reversed(range(config.pred_len)):
            pred_flat = pred_median[:, turbine_idx, step].flatten()
            target_flat = targets[:, turbine_idx, step].flatten()

            step_minutes = (step + 1) * 15
            # 透明度随步长增加而降低
            alpha = 0.2 + 0.3 * (1 - step / config.pred_len)

            ax.scatter(target_flat, pred_flat, c=[colors[step]], alpha=alpha, s=15, label=f'{step_minutes}分钟',
                       edgecolors='none')

        # 添加理想预测线
        all_targets = targets[:, turbine_idx, :].flatten()
        all_preds = pred_median[:, turbine_idx, :].flatten()
        min_val = min(all_targets.min(), all_preds.min())
        max_val = max(all_targets.max(), all_preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测', zorder=1000)

        ax.set_xlabel('真实功率 (MW)', fontsize=10)
        ax.set_ylabel('预测功率 (MW)', fontsize=10)
        ax.set_title(f'涡轮机 {turbine_ids[turbine_idx]}', fontsize=12)
        ax.legend(loc='best', fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig('./picture/predictions_scatter_by_step.tif', dpi=300, bbox_inches='tight')
    print("按预测步长分层的散点图已保存: predictions_scatter_by_step.tif")
    plt.close()

    print("\n所有可视化完成!")


# ===================== 主函数 =====================
def main():
    """主函数"""
    # 1. 配置参数
    # config = ModelConfig(
    #     seq_len=24,
    #     pred_len=3,
    #     hidden_dim=128,
    #     num_gnn_layers=3,
    #     num_tcn_layers=3,
    #     num_attention_layers=2,
    #     num_heads=8,
    #     dropout=0.2,
    #     spatial_k=8,
    #     wake_threshold_angle=30.0,
    #     wake_max_distance=1000.0,
    #     confidence_level=0.9,  # 90%置信水平
    #     batch_size=128,
    #     num_epochs=100,
    #     learning_rate=0.001,
    #     weight_decay=1e-4,
    #     train_ratio=0.7,
    #     val_ratio=0.15,
    #     test_ratio=0.15,
    #     plot_num_turbines=5,
    #     plot_num_steps=144
    # )
    config = ModelConfig()

    print("=" * 60)
    print("风电功率区间预测 - 分位数回归 + 图神经网络 + 交叉注意力")
    print("=" * 60)
    print(f"设备: {config.device}")
    print(f"输入序列长度: {config.seq_len} (*15分钟)")
    print(f"预测长度: {config.pred_len} (*15分钟)")
    print(f"置信水平: {config.confidence_level:.0%}")
    print(f"预测分位数: {config.quantiles}")
    print(f"隐藏维度: {config.hidden_dim}")
    print(f"Batch Size: {config.batch_size}")
    print("=" * 60)

    # 2. 加载数据
    print("\n正在加载数据...")
    df = pd.read_csv(f'./dataset/turbine_data_wide_select{config.year}_process.csv', parse_dates=['Tmstamp'], index_col='Tmstamp')
    turbine_coords = pd.read_csv(f'./dataset/turbine_coords{config.year}.csv')

    # 3. 特征工程
    print("正在进行特征工程...")
    fe = FeatureEngineer(turbine_coords, config.rotor_diameter, config.hub_height)
    df = fe.add_temporal_features(df)

    turbine_ids = sorted(set(int(col.split('_')[0]) for col in df.columns if '_Patv' in col))
    print(f"涡轮机数量: {len(turbine_ids)}")

    angle_cols = []
    for tid in turbine_ids:
        angle_cols.extend([f'{tid}_Wdir', f'{tid}_Ndir'])
    df = fe.angle_to_sincos(df, angle_cols)
    df = fe.compute_absolute_wind_direction(df, turbine_ids)

    # 4. 数据划分
    print("\n正在划分数据集...")
    total_len = len(df) - config.seq_len - config.pred_len + 1
    train_size = int(total_len * config.train_ratio)
    val_size = int(total_len * config.val_ratio)
    test_size = total_len - train_size - val_size

    print(f"训练集样本数: {train_size}")
    print(f"验证集样本数: {val_size}")
    print(f"测试集样本数: {test_size}")

    train_df = df.iloc[:train_size + config.seq_len + config.pred_len - 1].copy()
    val_df = df.iloc[train_size:train_size + val_size + config.seq_len + config.pred_len - 1].copy()
    test_df = df.iloc[train_size + val_size:].copy()

    # 创建数据集
    print("\n正在创建数据集...")
    train_dataset = WindPowerDataset(train_df, turbine_ids, turbine_coords, fe, config, fit_scaler=True)
    val_dataset = WindPowerDataset(val_df, turbine_ids, turbine_coords, fe, config, scaler_x=train_dataset.scaler_x,
                                   scaler_y=train_dataset.scaler_y, fit_scaler=False)
    test_dataset = WindPowerDataset(test_df, turbine_ids, turbine_coords, fe, config,scaler_x=train_dataset.scaler_x,
                                    scaler_y=train_dataset.scaler_y, fit_scaler=False)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # 5. 创建模型
    print("\n正在创建分位数回归模型...")
    model = QuantileSpatioTemporalGNN(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数总数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")

    # 6. 训练模型
    # model, train_losses, val_losses = train_model(model, train_loader, val_loader, config)
    #
    # # 7. 绘制训练曲线
    # plt.figure(figsize=(10, 6))
    # plt.plot(train_losses, label='Training Loss', linewidth=2)
    # plt.plot(val_losses, label='Validation Loss', linewidth=2)
    # plt.xlabel('Epochs')
    # plt.ylabel('Quantile Loss')
    # plt.title('The process of quantile regression training')
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.savefig('./picture/quantile_training_curve.tif', dpi=300, bbox_inches='tight')
    # print("\n训练曲线已保存")
    # plt.close()

    # 8. 测试和可视化
    preds, targets, metrics = test_and_visualize(model, test_loader, config, turbine_ids, train_dataset.scaler_y)

    print("\n" + "=" * 60)
    print("所有任务完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
