import numpy as np
import torch


class WakeEffectModel:
    """
    风电场尾流效应建模类 - 向量化优化版本
    基于Jensen模型和高斯模型的混合方案
    """

    def __init__(self, turbine_coords, rotor_diameter=82, hub_height=70):
        """
        参数:
            turbine_coords: DataFrame, 包含x, y坐标
            rotor_diameter: float, 风轮直径(米), 默认82m
            hub_height: float, 轮毂高度(米), 默认70m
        """
        self.turbine_coords = turbine_coords
        self.D = rotor_diameter  # 风轮直径
        self.H = hub_height  # 轮毂高度
        self.k = 0.06  # 尾流衰减系数 (Jensen/gaussian模型)
        self.alpha = 0.1  # 湍流强度系数

    def compute_wake_deficit_jensen(self, distance, thrust_coef=0.8):
        """
        Jensen尾流模型 - 计算速度亏损

        参数:
            distance: float, 下游距离(米)
            thrust_coef: float, 推力系数, 默认0.8

        返回:
            velocity_deficit: 速度亏损率 (0-1)，即 ΔU/U0
        """
        if distance <= 0:
            return 0.0

        # 尾流扩张半径: r_wake = D/2 + k*x
        wake_radius = self.D / 2 + self.k * distance

        # 轴线速度亏损: ΔU/U0 = (1 - √(1-Ct)) * (D/(2*r_wake))²
        deficit = (1 - np.sqrt(1 - thrust_coef)) * (self.D / (2 * wake_radius)) ** 2

        return np.clip(deficit, 0, 0.9)  # 限制最大亏损90%

    def compute_wake_deficit_gaussian(self, distance, lateral_offset, thrust_coef=0.8, turbulence_intensity=0.1):
        """
        高斯尾流模型 - 考虑横向扩散

        参数:
            distance: float, 轴向距离(米)
            lateral_offset: float, 横向偏移距离(米)
            thrust_coef: float, 推力系数
            turbulence_intensity: float, 湍流强度

        返回:
            velocity_deficit: 速度亏损率，即 ΔU/U0
        """
        if distance <= 0:
            return 0.0

        # 尾流宽度 (标准差): σ = k*x + D/√8
        # 湍流强度影响尾流扩张速率
        k_star = self.k * (1 + turbulence_intensity)
        sigma = k_star * distance + self.D / np.sqrt(8)

        # 轴线速度亏损: C = (1 - √(1-Ct))
        C = 1 - np.sqrt(1 - thrust_coef)

        # 轴线最大亏损: ΔU_max/U0 = C * (D/(2σ))²
        axial_deficit = C * (self.D / (2 * sigma)) ** 2

        # 高斯径向分布: exp(-r²/(2σ²))
        radial_factor = np.exp(-(lateral_offset ** 2) / (2 * sigma ** 2))

        # 总速度亏损
        deficit = axial_deficit * radial_factor

        return np.clip(deficit, 0, 0.9)

    def compute_power_reduction(self, velocity_deficit):
        """
        根据速度亏损计算功率降低
        基于风电机组功率曲线的三次方定律: P ∝ v³

        参数:
            velocity_deficit: float or array, 速度亏损率 (ΔU/U0)

        返回:
            power_reduction: 功率降低比例 (ΔP/P0)
        """
        # 尾流中的速度: U_wake = U0 * (1 - deficit)
        reduced_velocity = 1 - velocity_deficit

        # 功率比: P_wake/P0 = (U_wake/U0)³ = (1 - deficit)³
        power_ratio = reduced_velocity ** 3

        # 功率降低: ΔP/P0 = 1 - P_wake/P0
        power_reduction = 1 - power_ratio

        return np.clip(power_reduction, 0, 1)

    def estimate_thrust_coefficient(self, wind_speed, power_output=None):
        """
        估算推力系数 Ct

        推力系数与风速和运行状态相关：
        - 低风速 (< 额定风速): Ct ≈ 0.7-0.9
        - 额定风速附近: Ct ≈ 0.75-0.85
        - 高风速 (> 额定风速): Ct ≈ 0.2-0.4 (桨距角控制)

        参数:
            wind_speed: float, 风速 (m/s)
            power_output: float, 功率输出 (kW)，可选

        返回:
            Ct: 推力系数
        """
        # 典型风电机组参数
        rated_wind_speed = 12.0  # 额定风速 m/s
        cut_in_speed = 3.0  # 切入风速
        cut_out_speed = 25.0  # 切出风速

        if wind_speed < cut_in_speed or wind_speed > cut_out_speed:
            return 0.0

        if wind_speed < rated_wind_speed:
            # 低于额定风速: 最大功率追踪，高推力系数
            Ct = 0.88 - 0.12 * (wind_speed / rated_wind_speed)
        else:
            # 高于额定风速: 桨距角控制，低推力系数
            ratio = (wind_speed - rated_wind_speed) / (cut_out_speed - rated_wind_speed)
            Ct = 0.75 * np.exp(-2 * ratio)

        # 如果有功率输出，可以进一步修正
        if power_output is not None and power_output < 10:  # 几乎停机
            Ct *= 0.1

        return np.clip(Ct, 0.0, 0.95)

    def compute_wake_direction_alignment(self, wind_dir_i, pos_i, pos_j, wake_cone_angle=15):
        """
        计算机组j是否在机组i的尾流方向上

        参数:
            wind_dir_i: float, 机组i的风向(度, 0度为正北)
            pos_i: array, 机组i的位置 [x, y]
            pos_j: array, 机组j的位置 [x, y]
            wake_cone_angle: float, 尾流锥角(度)

        返回:
            alignment_score: float, 对齐得分(0-1)
            axial_distance: float, 轴向距离(米)
            lateral_distance: float, 横向距离(米)
        """
        # 位置差向量
        delta_pos = pos_j - pos_i
        distance = np.linalg.norm(delta_pos)

        if distance < 1e-6:
            return 0.0, 0.0, 0.0

        # 风向向量 (气象坐标系: 0度为正北, 顺时针)
        wind_rad = np.radians(270 - wind_dir_i)  # 转换为数学坐标系
        wind_vec = np.array([np.cos(wind_rad), np.sin(wind_rad)])

        # 位置向量标准化
        pos_vec_norm = delta_pos / distance

        # 计算轴向和横向距离
        axial_distance = np.dot(delta_pos, wind_vec)
        lateral_distance = abs(np.cross(delta_pos, wind_vec))

        # 只考虑下游机组 (axial_distance > 0)
        if axial_distance <= 0:
            return 0.0, 0.0, lateral_distance

        # 对齐得分: 基于角度偏差
        cos_angle = np.dot(pos_vec_norm, wind_vec)
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

        if angle_deg > wake_cone_angle:
            return 0.0, axial_distance, lateral_distance

        # 对齐得分: 角度越小得分越高
        alignment_score = 1.0 - (angle_deg / wake_cone_angle)

        return alignment_score, axial_distance, lateral_distance

    def compute_wake_direction_alignment_vectorized(self, wind_directions, positions, wake_cone_angle=15):
        """
        向量化版本：一次性计算所有机组对之间的尾流对齐关系

        参数:
            wind_directions: array [n], 每个机组的风向(度)
            positions: array [n, 2], 所有机组的位置 [x, y]
            wake_cone_angle: float, 尾流锥角(度)

        返回:
            alignment_matrix: array [n, n], 对齐得分矩阵
            axial_dist_matrix: array [n, n], 轴向距离矩阵
            lateral_dist_matrix: array [n, n], 横向距离矩阵
        """
        n = len(positions)

        # 1. 计算所有位置差向量 [n, n, 2]
        delta_pos = positions[None, :, :] - positions[:, None, :]  # [n, n, 2]  NumPy广播技巧

        # 2. 计算距离 [n, n]                                       # distances[i, j] = sqrt((x_j - x_i)² + (y_j - y_i)²)
        distances = np.linalg.norm(delta_pos, axis=2)  # [n, n]  # axis=2 表示沿着最后一维(x, y坐标)计算欧氏距离
        distances = np.where(distances < 1e-6, 1e-6, distances)  # 避免除零

        # 3. 位置向量标准化 [n, n, 2]
        pos_vec_norm = delta_pos / distances[:, :, None]

        # 4. 计算风向向量 [n, 2]
        wind_rad = np.radians(270 - wind_directions)
        wind_vec = np.stack([np.cos(wind_rad), np.sin(wind_rad)], axis=1)  # [n, 2]

        # 5. 计算轴向距离 [n, n]                    # 等价于: axial_dist_matrix[i, j] = delta_pos[i, j, :] · wind_vec[i, :]
        axial_dist_matrix = np.einsum('ijk,ik->ij', delta_pos, wind_vec)

        # 6. 计算横向距离 [n, n]                    # lateral_dist_matrix[i, j] 表示机组j偏离机组i风向中心线的距离
        lateral_dist_matrix = np.abs(
            delta_pos[:, :, 0] * wind_vec[:, 1:2] -
            delta_pos[:, :, 1] * wind_vec[:, 0:1]
        )                                                          # wind_vec[:, 1:2] 使用切片保持维度 [n, 1]，便于广播

        # 7. 计算对齐得分 [n, n]                         # cos_angle[i, j] = cos(∠(pos_vec_norm[i,j], wind_vec[i]))
        cos_angle = np.einsum('ijk,ik->ij', pos_vec_norm, wind_vec)  # 即: 从i到j的方向 与 机组i的风向 之间的夹角余弦
        cos_angle = np.clip(cos_angle, -1, 1)
        angle_deg = np.degrees(np.arccos(cos_angle))

        # 对齐得分                                      # alignment_matrix[i, j] 表示机组j受到机组i尾流影响的方向对齐程度
        alignment_matrix = np.zeros((n, n))
        mask = (axial_dist_matrix > 0) & (angle_deg <= wake_cone_angle)
        alignment_matrix[mask] = 1.0 - (angle_deg[mask] / wake_cone_angle)

        return alignment_matrix, axial_dist_matrix, lateral_dist_matrix

    def build_dynamic_wake_graph(self, wind_directions, wind_speeds=None, max_distance=2000, wake_cone_angle=15,
                                 min_wake_effect=0.05):
        """
        构建考虑物理尾流效应的动态图 - 向量化优化版本

        参数:
            wind_directions: array, 每个机组的风向 [n_turbines]
            wind_speeds: array, 每个机组的风速 [n_turbines] (用于估算推力系数)
            max_distance: float, 最大影响距离(米)
            wake_cone_angle: float, 尾流锥角(度)
            min_wake_effect: float, 最小尾流影响阈值

        返回:
            edge_index: tensor, 边索引 [2, num_edges]
            edge_attr: tensor, 边属性 [num_edges, 1]
        """
        coords = self.turbine_coords[['x', 'y']].values
        n = len(coords)

        # 处理输入
        if isinstance(wind_directions, (int, float)):
            wind_directions = np.full(n, wind_directions)

        if wind_speeds is None:
            wind_speeds = np.full(n, 10.0)
        elif isinstance(wind_speeds, (int, float)):
            wind_speeds = np.full(n, wind_speeds)

        # 1. 向量化计算推力系数 [n]
        Ct = np.array([self.estimate_thrust_coefficient(ws) for ws in wind_speeds])

        # 2. 向量化计算几何关系 [n, n]
        alignment_matrix, axial_dist_matrix, lateral_dist_matrix = \
            self.compute_wake_direction_alignment_vectorized(wind_directions, coords, wake_cone_angle)

        # 3. 筛选有效边
        mask = (alignment_matrix > 0.01) & (axial_dist_matrix > 0) & (axial_dist_matrix <= max_distance)

        if not np.any(mask):
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1), dtype=torch.float)

        # 4. 提取有效边的索引
        i_idx, j_idx = np.where(mask)

        # 5. 批量计算尾流参数
        axial_dists = axial_dist_matrix[i_idx, j_idx]              # shape: [num_edges]
        lateral_dists = lateral_dist_matrix[i_idx, j_idx]          # shape: [num_edges]
        Ct_values = Ct[i_idx]                                      # shape: [num_edges]
        alignments = alignment_matrix[i_idx, j_idx]                # shape: [num_edges]

        # 6. 批量计算速度亏损
        k_star = self.k * (1 + self.alpha)
        sigma = k_star * axial_dists + self.D / np.sqrt(8)
        C = 1 - np.sqrt(1 - Ct_values)
        axial_deficit = C * (self.D / (2 * sigma)) ** 2
        radial_factor = np.exp(-(lateral_dists ** 2) / (2 * sigma ** 2))
        velocity_deficits = np.clip(axial_deficit * radial_factor, 0, 0.9)

        # 7. 计算距离衰减和尾流强度
        distance_decay = np.exp(-axial_dists / (10 * self.D))
        wake_strength = alignments * velocity_deficits * distance_decay         # shape: [num_edges]

        # 8. 构建输出
        edge_index = np.stack([i_idx, j_idx], axis=0)  # [2, num_edges]
        edge_attr = wake_strength[:, None]  # [num_edges, 1]

        return torch.tensor(edge_index, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float)

    def build_multi_wake_graph(self, wind_directions, wind_speeds=None, power_outputs=None,
                               max_distance=2000, wake_cone_angle=15, min_wake_effect=0.05):
        """
        构建考虑多重尾流叠加效应的图 - 向量化优化版本

        参数:
            wind_directions: array, 风向
            wind_speeds: array, 风速 (用于估算推力系数)
            power_outputs: array, 功率输出 (用于进一步修正推力系数)
            max_distance: float, 最大距离
            wake_cone_angle: float, 尾流锥角(度)
            min_wake_effect: float, 最小影响阈值

        返回:
            edge_index, edge_attr
        """
        coords = self.turbine_coords[['x', 'y']].values
        n = len(coords)

        if isinstance(wind_directions, (int, float)):
            wind_directions = np.full(n, wind_directions)

        if wind_speeds is None:
            wind_speeds = np.full(n, 10.0)
        elif isinstance(wind_speeds, (int, float)):
            wind_speeds = np.full(n, wind_speeds)

        # 1. 向量化计算推力系数
        Ct = np.zeros(n)
        for i in range(n):
            Ct[i] = self.estimate_thrust_coefficient(
                wind_speeds[i],
                power_outputs[i] if power_outputs is not None else None
            )

        # 2. 向量化计算几何关系
        alignment_matrix, axial_dist_matrix, lateral_dist_matrix = \
            self.compute_wake_direction_alignment_vectorized(wind_directions, coords, wake_cone_angle)

        # 3. 筛选有效边并批量计算速度亏损
        mask = (alignment_matrix > 0.01) & (axial_dist_matrix > 0) & (axial_dist_matrix <= max_distance)

        if not np.any(mask):
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1), dtype=torch.float)

        i_idx, j_idx = np.where(mask)
        axial_dists = axial_dist_matrix[i_idx, j_idx]
        lateral_dists = lateral_dist_matrix[i_idx, j_idx]
        Ct_values = Ct[i_idx]

        # 批量计算速度亏损
        k_star = self.k * (1 + self.alpha)
        sigma = k_star * axial_dists + self.D / np.sqrt(8)
        C = 1 - np.sqrt(1 - Ct_values)
        axial_deficit = C * (self.D / (2 * sigma)) ** 2
        radial_factor = np.exp(-(lateral_dists ** 2) / (2 * sigma ** 2))
        velocity_deficits = np.clip(axial_deficit * radial_factor, 0, 0.9)

        # 4. 过滤小影响
        valid_mask = velocity_deficits > min_wake_effect

        if not np.any(valid_mask):
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1), dtype=torch.float)

        i_idx = i_idx[valid_mask]
        j_idx = j_idx[valid_mask]
        velocity_deficits = velocity_deficits[valid_mask]
        axial_dists = axial_dists[valid_mask]

        # 5. 多重尾流叠加 (RSS方法)
        cumulative_deficit = np.zeros(n)
        for j in range(n):
            mask_j = (j_idx == j)
            if np.any(mask_j):
                cumulative_deficit[j] = np.sqrt(np.sum(velocity_deficits[mask_j] ** 2))

        # 6. 计算边属性
        distance_decay = np.exp(-axial_dists / (10 * self.D))
        cumulative_weight = velocity_deficits / (cumulative_deficit[j_idx] + 1e-6)
        wake_strength = cumulative_weight * distance_decay

        # 7. 构建输出
        edge_index = np.stack([i_idx, j_idx], axis=0)
        edge_attr = wake_strength[:, None]  # [num_edges, 1]

        return torch.tensor(edge_index, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float)
