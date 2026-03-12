import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ===================== 交叉注意力模块 =====================
class FeedForwardNetwork(nn.Module):
    """前馈神经网络FFN"""

    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model  # 默认扩展4倍

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # 使用GELU激活函数

    def forward(self, x):
        # x: [batch, num_nodes, d_model]
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        # x = self.dropout(x)
        return x


class CrossAttention(nn.Module):
    """交叉注意力机制：Query从一个特征来，Key和Value从另一个特征来"""

    def __init__(self, d_model, num_heads=8, dropout=0.1, d_ff=None):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        # 注意力后的LayerNorm
        self.attn_norm = nn.LayerNorm(d_model)

        # 将输出线性层替换为FFN
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)

        # FFN后的LayerNorm
        self.ffn_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, mask=None):
        """
        query: [batch, num_nodes, d_model] - 被更新的特征
        key_value: [batch, num_nodes, d_model] - 用于更新query的条件特征
        """
        batch_size = query.size(0)

        # Linear projections
        q = self.q_linear(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_linear(key_value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_linear(key_value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        # attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 注意力输出 + 残差 + LayerNorm
        context = self.attn_norm(query + context)

        # FFN + 残差 + LayerNorm
        ffn_out = self.ffn(context)
        output = self.ffn_norm(context + ffn_out)

        return output


class GatedFusion(nn.Module):
    """门控融合机制：自适应融合时间和空间特征"""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()

        # 门控网络：输入是时间和空间特征的拼接
        self.gate_network = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()  # 输出0-1之间的权重
        )

        # 可选：添加一个额外的变换层
        self.transform = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, temporal_features, spatial_features):
        """
        temporal_features: [batch, num_nodes, d_model]
        spatial_features: [batch, num_nodes, d_model]

        返回:
        fused_features: [batch, num_nodes, d_model]
        """
        # 拼接两个特征用于计算门控权重
        concat_features = torch.cat([temporal_features, spatial_features], dim=-1)

        # 计算门控权重 (0到1之间)
        gate = self.gate_network(concat_features)  # [batch, num_nodes, d_model]

        # 门控融合：gate控制时间特征的比重，(1-gate)控制空间特征的比重
        fused = gate * temporal_features + (1 - gate) * spatial_features

        # 可选：额外的非线性变换
        # fused = self.transform(fused)

        return fused


class SpatioTemporalCrossAttention(nn.Module):
    """
    时空交叉注意力：
    1. 时间特征在空间条件下更新
    2. 空间特征在时间条件下更新
    """

    def __init__(self, d_model, num_heads=8, dropout=0.1, d_ff=None):
        super().__init__()

        # 时间特征被空间特征增强
        self.temporal_cross_attn = CrossAttention(d_model, num_heads, dropout, d_ff)

        # 空间特征被时间特征增强
        self.spatial_cross_attn = CrossAttention(d_model, num_heads, dropout, d_ff)

        self.dropout = nn.Dropout(dropout)

    def forward(self, temporal_features, spatial_features):
        """
        temporal_features: [batch, num_nodes, d_model] - 时间维度聚合后的特征
        spatial_features: [batch, num_nodes, d_model] - 空间维度传播后的特征

        返回:
        updated_temporal: 时间特征在空间条件下的更新
        updated_spatial: 空间特征在时间条件下的更新
        """

        # 1. 时间特征在空间条件下更新 (Query来自时间，Key/Value来自空间)
        # CrossAttention内部已包含残差连接和LayerNorm
        updated_temporal = self.temporal_cross_attn(
            query=temporal_features,  # 时间特征作为Query
            key_value=spatial_features  # 空间特征作为Key/Value
        )

        # 2. 空间特征在时间条件下更新 (Query来自空间，Key/Value来自时间)
        # CrossAttention内部已包含残差连接和LayerNorm
        updated_spatial = self.spatial_cross_attn(
            query=spatial_features,  # 空间特征作为Query
            key_value=temporal_features  # 时间特征作为Key/Value
        )

        return updated_temporal, updated_spatial
