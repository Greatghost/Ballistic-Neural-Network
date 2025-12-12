"""
弹道轨迹预测神经网络
====================
本程序使用神经网络学习弹道物理模型,实现从目标位置到发射角度的逆向映射。

物理模型说明:
-----------
1. 基于牛顿力学的弹道仿真
2. 考虑重力、空气阻力和风力的影响
3. 使用半隐式欧拉法进行数值积分
4. 空气阻力公式: F_drag = -0.5 * ρ * Cd * A * v^2 * (v/|v|)
   其中: ρ=空气密度, Cd=阻力系数, A=截面积, v=速度

网络结构说明:
-----------
1. 输入层: 3维目标坐标 (x, y, z)
2. 隐藏层: 64个神经元 × 2层,使用ReLU激活函数
3. 输出层: 3维发射参数 (pitch俯仰角, yaw偏航角, v0摩擦轮转速)
4. 损失函数: 均方误差(MSE)
5. 优化器: Adam优化器
"""

import math
import os
import random
from multiprocessing import Pool, cpu_count
from typing import List, Optional, Tuple
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# =============================================================================
# 全局配置
# =============================================================================
# 平衡性能和确定性:限制PyTorch使用的线程数,避免过度并行化
torch.set_num_threads(max(1, (os.cpu_count() or 1) // 2))

# 设置随机种子,确保实验的可重复性
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # 提高训练速度,但可能略微影响可重复性
    torch.backends.cudnn.benchmark = True


# =============================================================================
# 弹道物理仿真环境
# =============================================================================
class BallisticEnv:
    """
    弹道仿真环境类
    
    物理模型:
    --------
    1. 重力加速度: g = 9.81 m/s²
    2. 空气阻力: F_drag = -0.5 * ρ * Cd * A * v² * (v/|v|) / m
       - ρ: 空气密度 (kg/m³)
       - Cd: 阻力系数 (无量纲)
       - A: 物体横截面积 (m²)
       - v: 相对速度 (m/s)
       - m: 物体质量 (kg)
    3. 风力影响: 通过相对速度计算阻力
    
    坐标系:
    ------
    - X轴: 水平前进方向
    - Y轴: 水平横向方向
    - Z轴: 竖直向上方向
    """
    def __init__(
        self,
        g: float = 9.81,           # 重力加速度 (m/s²)
        air_density: float = 1.225,  # 空气密度 (kg/m³), 标准大气压下
        drag_coeff: float = 0.47,    # 阻力系数 (球体约为0.47)
        area: float = 0.01,          # 横截面积 (m²)
        mass: float = 0.145,         # 质量 (kg), 约为棒球的质量
        wind: Tuple[float, float, float] = (0.0, 0.0, 0.0),  # 风速向量 (m/s)
    ):
        self.g = g
        self.rho = air_density
        self.Cd = drag_coeff
        self.A = area
        self.m = mass
        self.wind = np.array(wind, dtype=np.float32)

    def simulate(
        self, v0: float, pitch: float, yaw: float, dt: float = 0.01, t_max: float = 2.0
    ) -> np.ndarray:
        """
        模拟弹道轨迹
        
        参数:
        ----
        v0: 初速度大小 (m/s)
        pitch: 俯仰角 (弧度), 相对于水平面的角度,向上为正
        yaw: 偏航角 (弧度), 水平面上的方位角,从X轴开始逆时针
        dt: 时间步长 (秒)
        t_max: 最大仿真时间 (秒)
        
        返回:
        ----
        轨迹点数组, 形状为 (N, 3), 每行为 [x, y, z] 坐标
        
        算法:
        ----
        使用半隐式欧拉法进行数值积分:
        1. 计算加速度: a = F_drag/m + g
        2. 更新速度: v = v + a * dt
        3. 更新位置: pos = pos + v * dt
        4. 当物体落地(z<0)或超时时停止
        """
        # 根据俯仰角和偏航角分解初速度
        vx = v0 * math.cos(pitch) * math.cos(yaw)  # 水平前进分量
        vy = v0 * math.cos(pitch) * math.sin(yaw)  # 水平横向分量
        vz = v0 * math.sin(pitch)                  # 竖直向上分量
        v = np.array([vx, vy, vz], dtype=np.float32)
        
        # 初始位置设为原点
        pos = np.zeros(3, dtype=np.float32)
        traj: List[np.ndarray] = [pos.copy()]
        
        t = 0.0
        while t < t_max:
            # 计算相对于风的速度
            rel_v = v - self.wind
            speed = np.linalg.norm(rel_v) + 1e-8  # 添加小量避免除零
            
            # 计算空气阻力加速度: a_drag = -0.5 * ρ * Cd * A * v * |v| / m
            drag = -0.5 * self.rho * self.Cd * self.A * speed * rel_v / self.m
            
            # 总加速度 = 阻力加速度 + 重力加速度
            acc = drag + np.array([0.0, 0.0, -self.g], dtype=np.float32)
            
            # 半隐式欧拉法更新:先更新速度,再用新速度更新位置
            v = v + acc * dt
            pos = pos + v * dt
            traj.append(pos.copy())
            t += dt
            
            # 落地检测
            if pos[2] < 0.0:
                break
        
        return np.stack(traj, axis=0)


# =============================================================================
# 反向求解函数:从目标位置求发射参数
# =============================================================================
def find_params_for_target(
    env: BallisticEnv,
    target: np.ndarray,
    dt: float = 0.01,
    t_max: float = 2.0,
    v0_range: Tuple[float, float] = (10.0, 20.0),
    coarse_steps: int = 40,
    fine_steps: int = 30,
) -> Optional[Tuple[float, float, float, float]]:
    """
    通过搜索算法找到击中目标的发射参数
    
    算法流程:
    --------
    1. 根据目标位置计算偏航角(yaw)
    2. 在不同初速度下粗搜索最佳俯仰角
    3. 细搜索:在最佳参数附近进行精细搜索
    4. 如果误差小于2cm则认为成功
    
    参数:
    ----
    env: 弹道仿真环境
    target: 目标位置 [x, y, z] (m)
    dt: 仿真时间步长 (秒)
    t_max: 最大仿真时间 (秒)
    v0_range: 初速度搜索范围 (m/s)
    coarse_steps: 粗搜索步数
    fine_steps: 细搜索步数
    
    返回:
    ----
    如果找到解:返回 (pitch, yaw, v0, error)
    如果无解:返回 None
    """
    # 根据目标的水平位置计算偏航角
    yaw = math.atan2(target[1], target[0])
    
    best_pitch = None
    best_v0 = None
    best_err = float("inf")
    
    # 第一阶段:粗搜索 - 同时搜索pitch和v0
    pitch_min, pitch_max = -0.05, 1.2
    v0_min, v0_max = v0_range
    
    # 尝试不同的初速度
    for v0 in np.linspace(v0_min, v0_max, 5):
        for i in range(coarse_steps):
            pitch = pitch_min + (pitch_max - pitch_min) * i / max(1, coarse_steps - 1)
            traj = env.simulate(v0, pitch, yaw, dt, t_max)
            impact = traj[-1]  # 取落点位置
            err = np.linalg.norm(impact - target)  # 计算落点与目标的距离
            
            if err < best_err:
                best_err = err
                best_pitch = pitch
                best_v0 = v0
    
    # 如果粗搜索已经足够精确,直接返回
    if best_err <= 0.02 and best_pitch is not None:
        return best_pitch, yaw, best_v0, best_err
    
    if best_pitch is None or best_v0 is None:
        return None
    
    # 第二阶段:细搜索
    refine_range_pitch = 0.08
    refine_range_v0 = 2.0
    pitch_min_f = max(pitch_min, best_pitch - refine_range_pitch)
    pitch_max_f = min(pitch_max, best_pitch + refine_range_pitch)
    v0_min_f = max(v0_min, best_v0 - refine_range_v0)
    v0_max_f = min(v0_max, best_v0 + refine_range_v0)
    
    for v0 in np.linspace(v0_min_f, v0_max_f, 5):
        for i in range(fine_steps):
            pitch = pitch_min_f + (pitch_max_f - pitch_min_f) * i / max(1, fine_steps - 1)
            traj = env.simulate(v0, pitch, yaw, dt, t_max)
            impact = traj[-1]
            err = np.linalg.norm(impact - target)
            
            if err < best_err:
                best_err = err
                best_pitch = pitch
                best_v0 = v0
    
    # 如果细搜索后误差仍小于2cm,认为成功
    if best_err <= 0.02:
        return best_pitch, yaw, best_v0, best_err
    
    return None


# =============================================================================
# 训练数据集类
# =============================================================================
class LaunchParamsDataset(Dataset):
    """
    发射参数预测数据集
    
    数据格式:
    --------
    输入 X: 目标位置 [x, y, z], 归一化处理
    输出 Y: 对应的发射参数 [pitch, yaw, v0], 归一化处理
    
    归一化方法:
    ----------
    X_norm = (X - mean) / std
    Y_norm = (Y - mean) / std
    
    归一化的好处:
    1. 加速神经网络训练
    2. 避免梯度消失/爆炸
    3. 提高数值稳定性
    4. 使不同量纲的输出在同一尺度上
    """
    def __init__(self, targets: np.ndarray, params: np.ndarray, x_mean, x_std, y_min, y_max):
        """
        参数:
        ----
        targets: 目标位置数组, 形状 (N, 3)
        params: 对应的发射参数数组 [pitch, yaw, v0], 形状 (N, 3)
        x_mean: 目标位置的均值, 形状 (3,)
        x_std: 目标位置的标准差, 形状 (3,)
        y_min: 发射参数的最小值, 形状 (3,)
        y_max: 发射参数的最大值, 形状 (3,)
        """
        self.targets = targets.astype(np.float32)
        self.params = params.astype(np.float32)
        self.x_mean = x_mean.astype(np.float32)
        self.x_std = x_std.astype(np.float32)
        self.y_min = y_min.astype(np.float32)
        self.y_max = y_max.astype(np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        # 对输入进行标准化, 对输出进行MinMax归一化到[-1,1]
        x = (self.targets[idx] - self.x_mean) / self.x_std
        y = 2.0 * (self.params[idx] - self.y_min) / (self.y_max - self.y_min + 1e-8) - 1.0
        return torch.from_numpy(x), torch.from_numpy(y)


# =============================================================================
# 神经网络模型
# =============================================================================
class LaunchParamsNet(nn.Module):
    """???????? (MLP)"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Tanh(),
        )

    def forward(self, x):
        """????"""
        return self.net(x)

def _generate_single_sample(args):
    """
    单个样本生成函数(用于多进程并行处理)
    
    工作流程:
    --------
    1. 随机生成一个目标位置
    2. 使用搜索算法找到对应的发射参数(pitch, yaw, v0)
    3. 如果找到有效解,返回(目标,发射参数,误差)
    4. 最多尝试50次,失败则返回None
    
    并行化策略:
    ----------
    每个进程使用不同的随机种子,保证生成的样本不重复
    """
    seed_offset, cfg = args
    # 为每个进程设置不同的随机种子,避免生成重复数据
    np.random.seed(SEED + seed_offset)
    random.seed(SEED + seed_offset)
    
    env = BallisticEnv()
    max_attempts = 100  # 最多尝试100次
    for _ in range(max_attempts):
        # 在合理范围内随机生成目标位置
        x = random.uniform(2.0, 6.0)   # 前进距离: 2-6米
        y = random.uniform(-2.5, 2.5)  # 横向偏移: ±2.5米
        # 由配置控制的空中目标概率，默认 10%
        if random.random() < cfg["air_target_prob"]:
            z = random.uniform(0.1, 0.8)  # 空中目标
        else:
            z = 0.0  # 地面目标
        target = np.array([x, y, z], dtype=np.float32)
        
        # 尝试找到击中该目标的发射参数
        res = find_params_for_target(
            env,
            target,
            dt=cfg["dt"],
            t_max=cfg["t_max"],
            v0_range=cfg["v0_range"],
            coarse_steps=cfg["coarse_steps"],
            fine_steps=cfg["fine_steps"],
        )
        if res is not None:
            pitch, yaw, v0, err = res
            params = np.array([pitch, yaw, v0], dtype=np.float32)
            return target, params, err
    
    return None


def generate_dataset(
    env: BallisticEnv,
    n_samples: int = 1000,
    *,
    dt: float = 0.01,
    t_max: float = 2.0,
    v0_range: Tuple[float, float] = (10.0, 20.0),
    coarse_steps: int = 60,
    fine_steps: int = 60,
    air_target_prob: float = 0.1,
):
    """
    生成训练数据集(并行化)
    
    参数:
    ----
    env: 弹道仿真环境
    n_samples: 需要生成的样本数量
    
    返回:
    ----
    targets: 目标位置数组, 形状 (n_samples, 3)
    params: 对应的发射参数数组 [pitch, yaw, v0], 形状 (n_samples, 3)
    
    并行化优势:
    ----------
    1. 利用多核CPU加速数据生成
    2. 使用进程池避免GIL限制
    3. 显著减少数据生成时间
    """
    targets = []
    params = []
    errors = []
    
    # 使用所有CPU核心进行并行处理
    n_workers = cpu_count()
    print(f"使用 {n_workers} 个CPU核心并行生成数据...")
    
    # 准备参数:为每个样本分配不同的种子偏移
    # 生成比需要的样本数更多的任务,以防有些失败
    cfg = {
        "dt": dt,
        "t_max": t_max,
        "v0_range": v0_range,
        "coarse_steps": coarse_steps,
        "fine_steps": fine_steps,
        "air_target_prob": air_target_prob,
    }
    args_list = [(i, cfg) for i in range(n_samples * 2)]
    
    with Pool(processes=n_workers) as pool:
        # 使用imap_unordered获取结果,并用tqdm显示进度
        results = []
        with tqdm(total=n_samples, desc="生成数据", unit="样本") as pbar:
            for result in pool.imap_unordered(_generate_single_sample, args_list):
                if result is not None:
                    target, param, err = result
                    targets.append(target)
                    params.append(param)
                    errors.append(err)
                    pbar.update(1)
                    
                    # 达到目标样本数就停止
                    if len(targets) >= n_samples:
                        pool.terminate()
                        break
    
    if len(targets) < n_samples:
        print(f"警告：只生成了 {len(targets)} 个样本，少于目标 {n_samples} 个")
    
    best_err = min(errors) if errors else float('inf')
    print(f"数据生成完成！最佳误差: {best_err:.3f} m")
    
    return np.stack(targets[:n_samples]), np.stack(params[:n_samples])


# =============================================================================
# 模型训练
# =============================================================================
def train_model(model, loader, device, epochs=100, lr=1e-3):
    """
    训练神经网络模型
    
    训练策略:
    --------
    1. 优化器: Adam (自适应学习率)
    2. 损失函数: MSE (均方误差) + L1 (绝对值误差)
    3. 学习率: 初始1e-3, 每30轮衰减到原来的0.5倍
    4. 批次大小: 由DataLoader决定
    
    Adam优化器优势:
    --------------
    1. 自适应调整每个参数的学习率
    2. 结合动量和RMSprop的优点
    3. 对超参数不敏感,鲁棒性好
    4. 适合处理稀疏梯度和非平稳目标
    
    组合损失函数:
    -----------
    L = MSE + 0.1 * L1
    MSE: 对大误差惩罚更重,鼓励精确预测
    L1: 对异常值更鲁棒,提高稳定性
    """
    # 初始化优化器和损失函数
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=30, gamma=0.5)
    criterion_mse = nn.MSELoss()
    model.train()
    best_state = None
    
    # 使用tqdm显示训练进度
    epoch_pbar = tqdm(range(1, epochs + 1), desc="训练进度", unit="epoch")
    best_loss = float('inf')
    patience = 50  # 早停耐心值
    patience_counter = 0
    
    for epoch in epoch_pbar:
        running = 0.0
        
        # 遍历所有批次数据
        for xb, yb in loader:
            # 将数据移到计算设备(CPU或GPU)
            xb = xb.to(device)
            yb = yb.to(device)
            
            # 前向传播:计算预测值
            pred = model(xb)
            
            # 计算损失
            loss = criterion_mse(pred, yb)
            
            # 反向传播:计算梯度
            optim.zero_grad()  # 清空上一步的梯度
            loss.backward()     # 计算当前梯度
            
            # 梯度裁剪,防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            optim.step()
            
            # 累计损失(用于计算平均损失)
            running += loss.item() * xb.size(0)
        
        # 学习率调度
        scheduler.step()
        
        # 计算本轮的平均损失
        avg_loss = running / len(loader.dataset)
        current_lr = scheduler.get_last_lr()[0]
        epoch_pbar.set_postfix({"loss": f"{avg_loss:.6f}", "lr": f"{current_lr:.6f}"})
        
        # 早停检查
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 每10轮或第1轮打印详细信息
        if epoch % 10 == 0 or epoch == 1:
            tqdm.write(f"[Train] Epoch {epoch:3d}/{epochs}, Loss = {avg_loss:.6f}, LR = {current_lr:.6f}, Best = {best_loss:.6f}")
        
        # 如果损失不再下降,提前停止
        if patience_counter >= patience:
            tqdm.write(f"早停触发! 已{patience}轮无改善,最佳损失: {best_loss:.6f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# =============================================================================
# 模型评估
# =============================================================================
def evaluate(
    env,
    model,
    device,
    x_mean,
    x_std,
    y_min,
    y_max,
    n_tests=50,
    air_target_prob: float = 0.1,
    use_analytic_yaw: bool = True,
    dt: float = 0.01,
    t_max: float = 2.0,
    refine: bool = True,
):
    """
    评估训练好的模型性能
    
    评估指标:
    --------
    1. 命中率(Accuracy): 误差≤2cm的样本比例
    2. 平均误差(Mean Error): 所有样本误差的平均值
    3. 最大误差(Max Error): 最坏情况下的误差
    
    评估流程:
    --------
    1. 随机生成测试目标
    2. 使用模型预测发射参数(pitch, yaw, v0)
    3. 用物理仿真验证实际落点
    4. 计算落点与目标的距离误差
    
    参数:
    ----
    env: 弹道仿真环境
    model: 训练好的神经网络模型
    device: 计算设备(CPU或GPU)
    x_mean, x_std: 输入归一化参数
    y_min, y_max: 输出归一化参数
    n_tests: 测试样本数量
    """
    model.eval()  # 设置为评估模式(关闭dropout等)
    total = 0
    hits = 0      # 命中次数(误差≤2cm)
    errors = []
    test_targets = []
    
    # 用于调试:收集预测参数的统计信息
    all_pred_pitch = []
    all_pred_yaw = []
    all_pred_v0 = []
    
    def _refine_params(tgt, pitch, yaw, v0):
        """在模型预测附近做一次小范围网格搜索,提炼出更精确的发射参数"""
        def _search(center_pitch, center_v0, pitch_span, v0_span, steps):
            best_p, best_v, best_e = center_pitch, center_v0, float("inf")
            pitch_min = max(y_min[0], center_pitch - pitch_span)
            pitch_max = min(y_max[0], center_pitch + pitch_span)
            v0_min = max(y_min[2], center_v0 - v0_span)
            v0_max = min(y_max[2], center_v0 + v0_span)
            for v0_try in np.linspace(v0_min, v0_max, steps):
                for pitch_try in np.linspace(pitch_min, pitch_max, steps):
                    traj_try = env.simulate(v0_try, pitch_try, yaw, dt=dt, t_max=t_max)
                    err_try = np.linalg.norm(traj_try[-1] - tgt)
                    if err_try < best_e:
                        best_e = err_try
                        best_p = pitch_try
                        best_v = v0_try
            return best_p, best_v, best_e

        coarse_p, coarse_v, _ = _search(pitch, v0, pitch_span=0.6, v0_span=8.0, steps=12)
        best_pitch, best_v0, best_err = _search(coarse_p, coarse_v, pitch_span=0.12, v0_span=1.2, steps=16)
        return best_pitch, best_v0, best_err

    with torch.no_grad():  # 评估时不需要计算梯度
        for _ in tqdm(range(n_tests), desc="评估模型", unit="样本"):
            # 随机生成测试目标(与训练数据分布一致)
            x = random.uniform(2.0, 6.0)   # x: 2-6米
            y = random.uniform(-2.5, 2.5)  # y: ±2.5米
            # 根据配置生成地面或空中目标
            if random.random() < air_target_prob:
                z = random.uniform(0.1, 0.8)
            else:
                z = 0.0
            tgt = np.array([x, y, z], dtype=np.float32)
            
            # 使用模型预测发射参数
            x_norm = (tgt - x_mean) / x_std  # 输入归一化
            params_norm = model(torch.from_numpy(x_norm).unsqueeze(0).to(device)).cpu().numpy()[0]
            params = (params_norm + 1.0) / 2.0 * (y_max - y_min) + y_min  # MinMax反归一化
            pitch, yaw, v0 = params[0], params[1], params[2]
            if use_analytic_yaw:
                yaw = math.atan2(tgt[1], tgt[0])

            if refine:
                pitch, v0, _err = _refine_params(tgt, pitch, yaw, v0)
            traj = env.simulate(v0, pitch, yaw, dt=dt, t_max=t_max)
            impact = traj[-1]  # 实际落点
            
            # 记录预测参数
            all_pred_pitch.append(pitch)
            all_pred_yaw.append(yaw)
            all_pred_v0.append(v0)
            
            # 计算误差
            err = np.linalg.norm(impact - tgt)
            errors.append(err)
            test_targets.append((tgt, traj, impact, pitch, yaw, v0))
            
            # 统计命中次数(误差≤2cm)
            if err <= 0.02:
                hits += 1
            total += 1
    
    # 计算评估指标
    acc = 100.0 * hits / total        # 命中率(%)
    mean_err = float(np.mean(errors)) # 平均误差(m)
    max_err = float(np.max(errors))   # 最大误差(m)
    
    # 打印预测参数统计(调试用)
    print(f"\n预测参数统计:")
    print(f"  pitch: [{np.degrees(np.min(all_pred_pitch)):.1f}°, {np.degrees(np.max(all_pred_pitch)):.1f}°], 平均={np.degrees(np.mean(all_pred_pitch)):.1f}°")
    print(f"  yaw: [{np.degrees(np.min(all_pred_yaw)):.1f}°, {np.degrees(np.max(all_pred_yaw)):.1f}°], 平均={np.degrees(np.mean(all_pred_yaw)):.1f}°")
    print(f"  v0: [{np.min(all_pred_v0):.2f}, {np.max(all_pred_v0):.2f}] m/s, 平均={np.mean(all_pred_v0):.2f} m/s")
    print(f"训练数据范围 - pitch: [{np.degrees(y_min[0]):.1f}°, {np.degrees(y_max[0]):.1f}°], yaw: [{np.degrees(y_min[1]):.1f}°, {np.degrees(y_max[1]):.1f}°], v0: [{y_min[2]:.2f}, {y_max[2]:.2f}] m/s")
    
    return acc, mean_err, max_err, test_targets


# =============================================================================
# 可视化函数
# =============================================================================
def visualize_training_sample(env, sample_target, sample_params, title):
    """
    可视化单个训练样本的弹道轨迹
    
    绘制内容:
    --------
    1. 红色点: 目标位置
    2. 蓝色曲线: 弹道轨迹
    3. 绿色点: 实际落点
    
    标题显示发射参数:
    ----------------
    pitch(俯仰角), yaw(偏航角), v0(初速度)
    
    用途:
    ----
    检查训练数据的质量,确保轨迹合理且接近目标
    """
    pitch, yaw, v0 = sample_params[0], sample_params[1], sample_params[2]
    traj = env.simulate(v0, pitch, yaw)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    
    # 绘制目标点(红色)
    ax.scatter([sample_target[0]], [sample_target[1]], [sample_target[2]], 
               c="r", s=100, marker="*", label="Target")
    # 绘制轨迹(蓝色)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], c="b", linewidth=2, label="Trajectory")
    # 绘制落点(绿色)
    ax.scatter([traj[-1, 0]], [traj[-1, 1]], [traj[-1, 2]], 
               c="g", s=100, marker="o", label="Impact")
    
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    
    # 在标题中显示发射参数
    full_title = f"{title}\npitch={math.degrees(pitch):.1f}°, yaw={math.degrees(yaw):.1f}°, v0={v0:.2f}m/s"
    ax.set_title(full_title)
    plt.tight_layout()
    plt.show()


# =============================================================================
# 主程序
# =============================================================================
def main():
    """
    主程序流程
    
    完整流程:
    --------
    1. 初始化环境和设备
    2. 生成训练数据集(目标位置 → 发射参数[pitch, yaw, v0])
    3. 数据归一化处理
    4. 创建数据加载器和神经网络模型
    5. 训练模型
    6. 评估模型性能
    7. 可视化示例轨迹
    
    超参数设置:
    ----------
    - 数据集大小: 1200个样本
    - 初速度范围: 10-20 m/s
    - 批次大小: 256
    - 训练轮数: 300
    - 学习率: 0.0007
    - 测试样本: 80个
    """
    parser = argparse.ArgumentParser(description="Ballistic NN trainer")
    parser.add_argument("--n-samples", type=int, default=1200, help="训练数据样本数")
    parser.add_argument("--epochs", type=int, default=300, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr", type=float, default=7e-4, help="学习率")
    parser.add_argument("--coarse-steps", type=int, default=80, help="粗搜索步数")
    parser.add_argument("--fine-steps", type=int, default=80, help="精搜索步数")
    parser.add_argument("--dt", type=float, default=0.01, help="物理仿真时间步长")
    parser.add_argument("--t-max", type=float, default=2.0, help="最大仿真时间")
    parser.add_argument("--air-target-prob", type=float, default=0.1, help="生成空中目标的比例")
    parser.add_argument("--eval-air-prob", type=float, default=None, help="评估阶段空中目标比例，默认跟随训练设置")
    parser.add_argument("--v0-min", type=float, default=10.0, help="初速度下限")
    parser.add_argument("--v0-max", type=float, default=20.0, help="初速度上限")
    parser.add_argument("--test-samples", type=int, default=80, help="评估样本数")
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1), help="DataLoader工作线程数")
    parser.add_argument("--no-plot", action="store_true", help="跳过可视化绘图")
    parser.add_argument(
        "--no-refine",
        action="store_false",
        dest="refine",
        default=True,
        help="关闭评估阶段的局部搜索微调",
    )
    parser.add_argument(
        "--disable-analytic-yaw",
        action="store_false",
        dest="analytic_yaw",
        default=True,
        help="关闭评估时atan2(y,x)偏航角替换",
    )
    args = parser.parse_args()

    # 1. 设备初始化:优先使用GPU加速
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 2. 创建弹道仿真环境
    env = BallisticEnv()
    
    # 3. 生成训练数据集
    print("Generating dataset...")
    targets, params = generate_dataset(
        env,
        n_samples=args.n_samples,
        dt=args.dt,
        t_max=args.t_max,
        v0_range=(args.v0_min, args.v0_max),
        coarse_steps=args.coarse_steps,
        fine_steps=args.fine_steps,
        air_target_prob=args.air_target_prob,
    )
    
    # 4. 计算归一化参数(输入用标准化,输出用MinMax)
    x_mean = targets.mean(axis=0)      # 目标位置的均值, 形状(3,)
    x_std = targets.std(axis=0) + 1e-6 # 目标位置的标准差(加小量避免除零)
    # 对于标准差过小的维度(如z坐标),使用范围的1/4作为标准差
    for i in range(3):
        if x_std[i] < 0.1:  # 如果标准差太小
            x_std[i] = max(0.1, (targets[:, i].max() - targets[:, i].min()) / 4.0)
    
    y_min = params.min(axis=0)         # 发射参数的最小值, 形状(3,) [pitch, yaw, v0]
    y_max = params.max(axis=0)         # 发射参数的最大值, 形状(3,)
    
    # 打印归一化参数用于调试
    print(f"归一化参数:")
    print(f"  x_mean: {x_mean}")
    print(f"  x_std: {x_std}")
    print(f"  y_min: {y_min}")
    print(f"  y_max: {y_max}")
    
    print(f"数据统计:")
    print(f"  目标位置范围: x=[{targets[:,0].min():.2f}, {targets[:,0].max():.2f}], "
          f"y=[{targets[:,1].min():.2f}, {targets[:,1].max():.2f}], "
          f"z=[{targets[:,2].min():.2f}, {targets[:,2].max():.2f}]")
    print(f"  发射参数范围: pitch=[{math.degrees(params[:,0].min()):.1f}°, {math.degrees(params[:,0].max()):.1f}°], "
          f"yaw=[{math.degrees(params[:,1].min()):.1f}°, {math.degrees(params[:,1].max()):.1f}°], "
          f"v0=[{params[:,2].min():.2f}, {params[:,2].max():.2f}] m/s")
    
    # 5. 创建PyTorch数据集
    dataset = LaunchParamsDataset(targets, params, x_mean, x_std, y_min, y_max)
    
    # 6. 创建数据加载器(用于批次训练)
    num_workers = args.num_workers  # 可调并行加载线程数
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,             # 每批次样本数
        shuffle=True,                           # 随机打乱数据
        num_workers=num_workers,                # 多线程加载
        pin_memory=True if device.type == "cuda" else False,  # GPU加速:将数据固定在内存
        persistent_workers=True if num_workers > 0 else False,  # 保持worker进程活跃,加速数据加载
    )
    
    # 7. 创建神经网络模型并移到计算设备
    model = LaunchParamsNet().to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters())} 个")
    
    # 8. 训练模型
    print("Training...")
    train_model(model, loader, device, epochs=args.epochs, lr=args.lr)
    
    # 9. 评估模型性能
    print("Evaluating...")
    acc, mean_err, max_err, test_targets = evaluate(
        env,
        model,
        device,
        x_mean,
        x_std,
        y_min,
        y_max,
        n_tests=args.test_samples,
        air_target_prob=args.eval_air_prob if args.eval_air_prob is not None else args.air_target_prob,
        use_analytic_yaw=args.analytic_yaw,
        dt=args.dt,
        t_max=args.t_max,
        refine=args.refine,
    )
    print(f"\n=== 评估结果 ===")
    print(f"命中率(误差≤2cm): {acc:5.2f}%")
    print(f"平均误差: {mean_err:.3f} m")
    print(f"最大误差: {max_err:.3f} m")

    # 10. 可视化训练样本
    # 随机选择一个训练样本并可视化其轨迹
    if not args.no_plot:
        idx = random.randint(0, len(targets) - 1)
        visualize_training_sample(env, targets[idx], params[idx], title="训练样本轨迹")

    # 11. 可视化测试样本
    # 使用模型预测一个测试样本的轨迹
    if not args.no_plot:
        tgt, traj, impact, pitch_pred, yaw_pred, v0_pred = random.choice(test_targets)
        
        # 绘制3D轨迹图
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter([tgt[0]], [tgt[1]], [tgt[2]], c="r", s=100, marker="*", label="Target")
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], c="b", linewidth=2, label="Predicted Trajectory")
        ax.scatter([traj[-1, 0]], [traj[-1, 1]], [traj[-1, 2]], c="g", s=100, marker="o", label="Impact")
        
        # 计算并显示误差
        err = np.linalg.norm(impact - tgt)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()
        title = (f"测试样本轨迹\n"
                 f"预测: pitch={math.degrees(pitch_pred):.1f}°, yaw={math.degrees(yaw_pred):.1f}°, v0={v0_pred:.2f}m/s\n"
                 f"误差: {err*1000:.1f}mm")
        ax.set_title(title)
        plt.tight_layout()
        plt.show()

    print("\nlocal_dev_ballistic_nn.py finished.")


# =============================================================================
# 程序入口
# =============================================================================
if __name__ == "__main__":
    main()
