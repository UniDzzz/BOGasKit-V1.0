import os
import shutil
import time
import subprocess
import math
import sys

from config import BO_initial_points, BO_initial_values, work_path, INPUT_LEN, PRED_LEN, STRIDE
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pandas as pd
from numba import njit
from skopt import Optimizer
from skopt.space import Real, Integer, Categorical

# ---------------------- Step 1: 初始化 BO 参数和基线模型训练 ----------------------
# BO参数：每次迭代采样的新点数m（默认1），最大迭代次数（默认20），早停判据（默认无改进迭代5次）
BO_points_per_iter = 1     # m: 每次迭代采样的新点数，默认1，可根据需要调整
BO_max_iter = 20           # 最大BO迭代次数，默认20，可根据需要调整
BO_early_stop_patience = 5 # 早停耐心值，当连续n次迭代无改进时提前停止，默认5

# 定义BO的搜索空间（温度T[K]，压强P[atm]，比例ratio）
temp_list = [1100 + 50*i for i in range(9)]   # 9个温度水平: [1100, 1150, …, 1500]
press_list = [2.0 + 0.5*i for i in range(9)]  # 9个压强水平: [2.0, 2.5, …, 6.0]
denoms     = np.linspace(25.0, 15.0, 9)    # [25.0, 23.75, 22.5, ..., 15.0]
ratio_list = [1.0 / d for d in denoms]     # [0.04, 0.042105..., 0.044444..., ..., 0.066666...]

search_space = [
    Categorical(temp_list, name="T"),
    Categorical(press_list, name="P"),
    Categorical(ratio_list, name="ratio"),
]
# 原始BO优化器初始化（不再使用直接ask，但保留以供参考）
optimizer_BO = Optimizer(dimensions=search_space, base_estimator='gp', acq_func='EI', acq_optimizer='auto', random_state=42)

# 建立组合索引映射，将(T, P, ratio)组合映射到[0, 728]的索引，用于729维输入编码
combo_to_index = {}
index_to_combo = {}
idx = 0
for T in temp_list:
    for P in press_list:
        for ratio in ratio_list:
            combo_to_index[(T, P, ratio)] = idx
            index_to_combo[idx] = (T, P, ratio)
            idx += 1

# 准备初始训练集和测试集目录
work_path = work_path.rstrip('/\\')
template_dir = os.path.join(work_path, "lammps_input_file")
total_data_dir = os.path.join(work_path, "Total_data")

initial_train_folders = [
    "1100K_2atm_1per15",
    "1100K_3atm_1per17.5",
    "1200K_2atm_1per17.5",
    "1200K_3atm_1per20",
    "1300K_2atm_1per20",
    "1300K_3atm_1per22.5"
]
initial_train_dirs = [os.path.join(total_data_dir, folder) for folder in initial_train_folders]

test_folders = [
    "1100K_2atm_1per25",
    "1100K_5atm_1per20",
    "1100K_6atm_1per17.5",
    "1200K_4atm_1per15",
    "1200K_4atm_1per25",
    "1200K_5atm_1per22.5",
    "1500K_2atm_1per17.5",
    "1500K_5atm_1per22.5"
]
test_dirs = [os.path.join(total_data_dir, "Test_Data", folder) for folder in test_folders]

# 解析目录名称获取(T, P, ratio)组合的函数
def parse_folder_name(name):
    # 例如: "1300K_3atm_1per22.5" -> (1300.0, 3.0, 1/22.5)
    parts = name.split('_')
    # parts 示例: ["1300K", "3atm", "1per22.5"]
    temp_str = parts[0]      # 如 "1300K"
    temp_val = float(temp_str[:-1])  # 去掉末尾'K'
    press_str = parts[1]     # 如 "3atm"
    press_val = float(press_str[:-3])  # 去掉末尾'atm'
    ratio_str = parts[2]     # 如 "1per22.5"
    ratio_val = None
    if ratio_str.startswith("1per"):
        denom = float(ratio_str[4:])
        ratio_val = 1.0 / denom
    else:
        ratio_val = float(ratio_str)
    return (float(temp_val), float(press_val), float(ratio_val))

# 记录已使用的训练组合索引和测试组合索引
used_indices = set()
for d in initial_train_dirs:
    combo = parse_folder_name(os.path.basename(d))
    if combo in combo_to_index:
        used_indices.add(combo_to_index[combo])
test_indices = set()
for d in test_dirs:
    combo = parse_folder_name(os.path.basename(d))
    if combo in combo_to_index:
        test_indices.add(combo_to_index[combo])

# 准备 GP代理模型 的初始训练数据（使用初始样本集和可选的用户提供样本）
surrogate_X = []
surrogate_y = []
# 检查用户是否提供了额外的初始样本集合及其dtw目标值
if 'BO_initial_points' in globals() and 'BO_initial_values' in globals() and BO_initial_points and BO_initial_values and len(BO_initial_points) == len(BO_initial_values):
    for sample, val in zip(BO_initial_points, BO_initial_values):
        vec = np.zeros(len(combo_to_index))
        # sample可能是单个组合或组合列表
        try:
            # 如果 sample 本身是组合元组 (T,P,ratio)
            combo_list = None
            if isinstance(sample, (list, tuple)) and len(sample) > 0 and isinstance(sample[0], (int, float)):
                # sample 是一个组合
                combo_list = [sample]
            else:
                # sample 是组合的可迭代列表
                combo_list = sample
            for combo in combo_list:
                idx = combo_to_index[(float(combo[0]), float(combo[1]), float(combo[2]))]
                vec[idx] = 1
                # 将这些组合索引也标记为已使用
                used_indices.add(idx)
        except Exception as e:
            print(f"Warning: 无法解析初始样本 {sample}: {e}")
        surrogate_X.append(vec)
        surrogate_y.append(float(val))


# 数据加载和处理函数
def load_data(dir_list, max_frames=1000):
    mats = []
    species_lists = []
    for d in dir_list:
        mat_path = os.path.join(d, 'species_time_matrix.npy')
        list_path = os.path.join(d, 'species_list.txt')
        if not os.path.exists(mat_path) or not os.path.exists(list_path):
            raise FileNotFoundError(f"缺少文件: {mat_path} 或 {list_path}，请确保仿真输出处理和物种统一成功完成。")
        mat = np.load(mat_path)  # 加载物种-时间矩阵
        mats.append(mat[:, :max_frames])  # 最多取 max_frames 帧数据
        with open(list_path, 'r') as f:
            species_lists.append([line.strip() for line in f if line.strip()])
    return mats, species_lists

# 定义DTW距离计算函数（使用Numba加速）
@njit
def dtw_distance_numba(a, b):
    n, m = a.shape[0], b.shape[0]
    DTW = np.full((n+1, m+1), np.inf)
    DTW[0, 0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = abs(a[i-1] - b[j-1])
            dp = DTW[i-1, j]
            if DTW[i, j-1] < dp:
                dp = DTW[i, j-1]
            if DTW[i-1, j-1] < dp:
                dp = DTW[i-1, j-1]
            DTW[i, j] = cost + dp
    return DTW[n, m]
# 预编译一次DTW函数
_ = dtw_distance_numba(np.array([0.0]), np.array([0.0])) #这一行代码的作用，是 提前触发 Numba 对 dtw_distance_numba 函数的 JIT 编译，从而在后续真正调用它计算 DTW 时，能够跳过第一次编译的延迟，让程序运行更流畅


# 计算评估指标（每个物种）
def compute_metrics(mat, forecast, species_list):
    x = mat        # 真实值
    y = forecast   # 预测值
    num_s, T = x.shape
    st_s, ed_s = 0, min(500, T)
    st_m, ed_m = ed_s, min(1000, T)
    st_l, ed_l = ed_m, T
    diff = x - y
    def safe_mean(arr, axis=None):
        return np.nanmean(arr, axis=axis)
    short_MSE = safe_mean(diff[:, st_s:ed_s]**2, axis=1)
    med_MSE   = safe_mean(diff[:, st_m:ed_m]**2, axis=1)
    long_MSE  = safe_mean(diff[:, st_l:ed_l]**2, axis=1)
    short_MAE = safe_mean(np.abs(diff[:, st_s:ed_s]), axis=1)
    med_MAE   = safe_mean(np.abs(diff[:, st_m:ed_m]), axis=1)
    long_MAE  = safe_mean(np.abs(diff[:, st_l:ed_l]), axis=1)
    eps = 1e-6
    def SMAPE(a, b):
        return 100 * np.nanmean(2 * np.abs(a - b) / (np.abs(a) + np.abs(b) + eps), axis=1)
    short_SMAPE = SMAPE(x[:, st_s:ed_s], y[:, st_s:ed_s])
    med_SMAPE   = SMAPE(x[:, st_m:ed_m], y[:, st_m:ed_m])
    long_SMAPE  = SMAPE(x[:, st_l:ed_l], y[:, st_l:ed_l])
    mean_x = np.mean(x, axis=1)
    mean_y = np.mean(y, axis=1)
    cov = np.mean((x - mean_x[:, None]) * (y - mean_y[:, None]), axis=1)
    std_x = np.std(x, axis=1)
    std_y = np.std(y, axis=1)
    pearson = cov / (std_x * std_y + eps)
    SSE = np.mean((y - x)**2, axis=1)
    var = np.mean((x - mean_x[:, None])**2, axis=1)
    r2 = 1 - SSE / (var + eps)
    w = 10
    true_slope = (x[:, w:] - x[:, :-w]) / w
    pred_slope = (y[:, w:] - y[:, :-w]) / w
    slope_mae = np.nanmean(np.abs(true_slope - pred_slope), axis=1)
    max_len = 200
    dtw_vals = np.empty(num_s)
    for i in range(num_s):
        a_seq = x[i]; b_seq = y[i]
        step = max(1, a_seq.shape[0] // max_len)
        dtw_vals[i] = dtw_distance_numba(a_seq[::step], b_seq[::step])
    metrics_list = []
    for i, name in enumerate(species_list):
        metrics_list.append({
            'species':      name,
            'pearson_corr': pearson[i],
            'r2':           r2[i],
            'dtw':          dtw_vals[i],
            'slope_mae':    slope_mae[i],
            'short_MSE':    short_MSE[i],
            'med_MSE':      med_MSE[i],
            'long_MSE':     long_MSE[i],
            'short_MAE':    short_MAE[i],
            'med_MAE':      med_MAE[i],
            'long_MAE':     long_MAE[i],
            'short_SMAPE':  short_SMAPE[i],
            'med_SMAPE':    med_SMAPE[i],
            'long_SMAPE':   long_SMAPE[i],
        })
    return metrics_list

# 滑动窗口切片函数，用于构造时间序列的输入输出片段
def create_windows(matrices, input_len=INPUT_LEN, pred_len=PRED_LEN, stride=STRIDE):
    X_list, Y_list = [], []
    for mat in matrices:
        num_species, T = mat.shape
        for start in range(0, T - input_len - pred_len + 1, stride):
            x = mat[:, start: start + input_len]
            y = mat[:, start + input_len: start + input_len + pred_len]
            X_list.append(x.T)
            Y_list.append(y.T)
    return np.stack(X_list), np.stack(Y_list)

# 定义PyTorch数据集类
class TimeSeriesDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# 定义TCN模型结构（Temporal Convolutional Network）
class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(out_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        res = x if self.downsample is None else self.downsample(x)
        if out.size(2) != res.size(2):
            out = out[:, :, :res.size(2)]
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i-1]
            out_ch = num_channels[i]
            padding = (kernel_size - 1) * dilation
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, stride=1,
                                        dilation=dilation, padding=padding, dropout=dropout))
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)

class TCNForecast(nn.Module):
    def __init__(self, input_dim, num_channels, kernel_size, pred_len):
        super(TCNForecast, self).__init__()
        self.tcn = TemporalConvNet(input_dim, num_channels, kernel_size)
        self.linear = nn.Linear(num_channels[-1], input_dim * pred_len)
        self.input_dim = input_dim
        self.pred_len  = pred_len
    def forward(self, x):
        x = x.transpose(1, 2)
        y = self.tcn(x)
        out = y[:, :, -1]
        pred = self.linear(out)
        return pred.view(-1, self.pred_len, self.input_dim)

# 选择设备（GPU或CPU）并设置TCN模型的超参数
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
hidden_channels = [64, 64, 64]
kernel_size = 3

# ---------------------- 基线：使用初始训练数据训练模型并评估 ----------------------
print("统一初始训练集和测试集的物种表示以构建基线模型...")
fss_script = os.path.join(work_path, "found_species_subsets.py")
if not os.path.exists(fss_script):
    raise FileNotFoundError("找不到脚本文件: found_species_subsets.py")
all_initial_files = [os.path.join(d, "species_list_initial.txt") for d in (initial_train_dirs + test_dirs)]
ret = subprocess.run(["python", fss_script] + all_initial_files, capture_output=True, text=True)
if ret.returncode != 0:
    print("found_species_subsets.py 脚本执行失败，尝试以内联方式执行...")
    with open(fss_script, 'r') as ff:
        code_text = ff.read()
    paths_list_str = repr([os.path.join(d, "species_list_initial.txt") for d in (initial_train_dirs + test_dirs)])
    code_text = code_text.replace('paths = "$1"', f'paths = {paths_list_str}')
    exec(compile(code_text, fss_script, 'exec'), {})
else:
    print("初始训练集和测试集物种统一完成。")

# 加载统一物种后的初始训练数据和测试数据
train_mats, train_species = load_data(initial_train_dirs)
test_mats,  test_species  = load_data(test_dirs)
X_train, Y_train = create_windows(train_mats)
X_test,  Y_test  = create_windows(test_mats)
train_loader = DataLoader(TimeSeriesDataset(X_train, Y_train), batch_size=32, shuffle=True)
test_loader  = DataLoader(TimeSeriesDataset(X_test,  Y_test), batch_size=32, shuffle=False)

# 初始化并训练TCN模型（基线模型）
input_dim = X_train.shape[2]
model = TCNForecast(input_dim, hidden_channels, kernel_size, PRED_LEN).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
print("开始训练基线TCN模型（使用初始数据集）...")
max_epochs = 200
patience = 10
best_val_loss = float('inf')
epochs_no_improve = 0
best_state_dict = None
for epoch in range(1, max_epochs + 1):
    model.train()
    train_loss = 0.0
    train_bar = tqdm(train_loader, desc=f"[Train] Epoch {epoch}/{max_epochs}", leave=False)
    for x_batch, y_batch in train_bar:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_bar.set_postfix(loss=f"{loss.item():.4f}")
    avg_train_loss = train_loss / len(train_loader)
    model.eval()
    val_loss = 0.0
    val_bar = tqdm(test_loader, desc=f"[Val] Epoch {epoch}/{max_epochs}", leave=False)
    with torch.no_grad():
        for x_batch, y_batch in val_bar:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            pred = model(x_batch)
            batch_loss = criterion(pred, y_batch).item()
            val_loss += batch_loss
            val_bar.set_postfix(val_loss=f"{batch_loss:.4f}")
    avg_val_loss = val_loss / len(test_loader)
    print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
    scheduler.step(avg_val_loss)
    if avg_val_loss < best_val_loss - 1e-6:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        best_state_dict = model.state_dict()
    else:
        epochs_no_improve += 1
        print(f"验证集指标未提升，连续{epochs_no_improve}次未提升。")
    if epochs_no_improve >= patience:
        print(f"提前停止训练于Epoch {epoch}（验证集超过{patience}轮无改进）。最佳Val Loss: {best_val_loss:.4f}")
        break
if best_state_dict is not None:
    model.load_state_dict(best_state_dict)
torch.save(model.state_dict(), os.path.join(work_path, "tcn_forecast_baseline.pth"))
print("已保存基线 TCN 模型参数至 tcn_forecast_baseline.pth")

# 评估基线模型在测试集上的表现
model.eval()
forecast_mats_sel = []
for mat in test_mats:
    num_s, T = mat.shape
    forecast = np.zeros_like(mat, dtype=float)
    forecast[:, :INPUT_LEN] = mat[:, :INPUT_LEN]
    with torch.no_grad():
        seq = torch.from_numpy(forecast[:, :INPUT_LEN].T).float().unsqueeze(0).to(device)
        for start in range(0, T - INPUT_LEN, PRED_LEN):
            out = model(seq)
            out = out.squeeze(0).cpu().numpy().T
            end = min(start + INPUT_LEN + PRED_LEN, T)
            forecast[:, start+INPUT_LEN:end] = out[:, : (end - (start + INPUT_LEN))]
            next_start = start + PRED_LEN
            seq = torch.from_numpy(forecast[:, next_start: next_start + INPUT_LEN].T).float().unsqueeze(0).to(device)
    forecast_mats_sel.append(forecast)
# 计算各项指标并输出基线模型结果
all_results = []
for mat, forecast, species_list in zip(test_mats, forecast_mats_sel, test_species):
    all_results.extend(compute_metrics(mat, forecast, species_list))
df_results = pd.DataFrame(all_results)
summary = df_results.mean(numeric_only=True).reset_index()
summary.columns = ['metric', 'mean']
baseline_dtw = summary[summary['metric'] == 'dtw']['mean'].iloc[0]
print("\n基线模型在所有测试集上的平均指标：")
print(summary)
print(f"\n**Baseline DTW objective value = {baseline_dtw:.3f}** （使用初始训练数据）\n")



# 训练GP代理模型（高斯过程回归）
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# 将基线结果添加到GP代理模型训练数据（如果先前没有提供）
if len(surrogate_X) == 0:
    vec = np.zeros(len(combo_to_index))
    for idx in used_indices:
        vec[idx] = 1
    surrogate_X.append(vec)
    surrogate_y.append(baseline_dtw)

kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-2))
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=0)

X_array = np.array(surrogate_X)
y_array = np.array(surrogate_y)
gp.fit(X_array, y_array)

# 定义使用GP代理模型选择新采样点的函数
def suggest_new_points(current_used_indices, model, m=1):
    current_vec = np.zeros(len(combo_to_index))
    for idx in current_used_indices:
        current_vec[idx] = 1
    # 候选点为未使用且非测试集的组合索引
    candidates = [i for i in range(len(combo_to_index)) if i not in current_used_indices and i not in test_indices]
    if m <= 0 or len(candidates) == 0:
        return []
    if m == 1:
        X_test = np.tile(current_vec, (len(candidates), 1))
        for j, cand in enumerate(candidates):
            X_test[j, cand] = 1
        preds = model.predict(X_test)
        best_idx = candidates[int(np.argmin(preds))]
        return [best_idx]
    else:
        selected_indices = []
        cur_used = set(current_used_indices)
        for j in range(m):
            # 更新当前选择向量
            cur_vec = np.zeros(len(combo_to_index))
            for idx in cur_used:
                cur_vec[idx] = 1
            # 当前剩余候选
            remaining_candidates = [i for i in candidates if i not in cur_used]
            if not remaining_candidates:
                break
            X_test = np.tile(cur_vec, (len(remaining_candidates), 1))
            for k, cand in enumerate(remaining_candidates):
                X_test[k, cand] = 1
            preds = model.predict(X_test)
            best_idx_local = remaining_candidates[int(np.argmin(preds))]
            selected_indices.append(best_idx_local)
            cur_used.add(best_idx_local)
        return selected_indices

# ---------------------- Step 2: BO优化循环 ----------------------
bo_history = []
bo_history.append({"iteration": 0, "dtw_mean": baseline_dtw, "points": "initial_set"})
best_dtw = baseline_dtw
no_improve_iter = 0
all_new_dirs = []
for iteration in range(1, BO_max_iter + 1):
    # 检查早停条件
    if no_improve_iter >= BO_early_stop_patience:
        print(f"在连续{BO_early_stop_patience}次迭代无改进后，提前终止BO优化（共进行{iteration-1}次迭代）。")
        break
    print(f"----- BO Iteration {iteration}/{BO_max_iter} -----")
    # 使用GP代理模型获取新的采样点集
    if 'BO_initial_point' in globals() and iteration == 1 and BO_initial_point:
        # 如果提供了 BO_initial_point，则在第一次迭代优先使用用户指定的初始点
        if isinstance(BO_initial_point[0], (list, tuple)):
            initial_samples = [tuple(map(float, pt)) for pt in BO_initial_point]
        else:
            initial_samples = [tuple(map(float, BO_initial_point))]
        new_samples = initial_samples
        # 将指定的初始点转换为索引，加入已使用集合
        new_indices = []
        for (T, P, ratio) in new_samples:
            idx = combo_to_index[(float(T), float(P), float(ratio))]
            new_indices.append(idx)
    else:
        new_indices = suggest_new_points(used_indices, gp, m=BO_points_per_iter)
        new_samples = [ index_to_combo[idx] for idx in new_indices ]
    print(f"选择的新采样超参数点: {new_samples}")
    iteration_new_dirs = []
    Mo3O9_count = 150
    for (T, P, ratio) in new_samples:
        denom = 1 / ratio
        if abs(denom - round(denom)) < 1e-6:
            denom_str = str(int(round(denom)))
        elif abs(denom * 2 - round(denom * 2)) < 1e-6:
            denom_str = f"{denom:.1f}"
        elif abs(denom * 4 - round(denom * 4)) < 1e-6:
            denom_str = f"{denom:.2f}"
        else:
            denom_str = f"{denom:.3f}"
        new_folder_name = f"{int(T)}K_{int(P)}atm_1per{denom_str}"
        new_dir = os.path.join(total_data_dir, new_folder_name)
        iteration_new_dirs.append(new_dir)
        all_new_dirs.append(new_dir)
        os.makedirs(new_dir, exist_ok=True)
        for filename in ["in.MoO3S", "ffield.reax.Mo_Al_O_S", "Mo3O9.dat", "S2.dat", "lammps_siyuan.slurm"]:
            src = os.path.join(template_dir, filename)
            dst = os.path.join(new_dir, filename)
            shutil.copy(src, dst)
        S2_count = round(Mo3O9_count * denom)
        kB = 1.380649e-23
        P_pa = P * 101325
        N_total = Mo3O9_count + S2_count
        length_m = ((N_total * kB * T) / P_pa) ** (1/3)
        length_angstrom = length_m * 1e10
        box_length = round(length_angstrom)
        in_file_path = os.path.join(new_dir, "in.MoO3S")
        with open(in_file_path, 'r') as f_in:
            lines = f_in.readlines()
        with open(in_file_path, 'w') as f_out:
            for line in lines:
                if line.strip().startswith("velocity all create"):
                    parts = line.split()
                    if len(parts) >= 4:
                        if '.' in parts[3]:
                            parts[3] = f"{T:.1f}"
                        else:
                            parts[3] = str(int(T))
                    line = " ".join(parts) + "\n"
                elif line.strip().startswith("fix") and " nvt " in line and " temp " in line:
                    parts = line.split()
                    if len(parts) >= 7 and parts[0] == "fix" and parts[1] == "2" and parts[3] == "nvt" and parts[4] == "temp":
                        parts[5] = str(int(T))
                        parts[6] = str(int(T))
                    line = " ".join(parts) + "\n"
                elif "create_atoms" in line and " mol " in line:
                    parts = line.split()
                    if "mol" in parts:
                        mol_index = parts.index("mol")
                        if mol_index + 1 < len(parts):
                            mol_type = parts[mol_index + 1]
                            if mol_type == "m2":
                                parts[3] = str(S2_count)
                    line = " ".join(parts) + "\n"
                elif line.strip().startswith("region") and " block " in line:
                    parts = line.split()
                    if len(parts) >= 9 and parts[2] == "block":
                        parts[4] = str(box_length)
                        parts[6] = str(box_length)
                        parts[8] = str(box_length)
                    line = " ".join(parts) + "\n"
                f_out.write(line)
        slurm_path = os.path.join(new_dir, "lammps_siyuan.slurm")
        with open(slurm_path, 'r') as sf:
            slurm_text = sf.read()
        if "#SBATCH" in slurm_text:
            slurm_text = slurm_text.replace("#SBATCH -J lammps_siyuan", f"#SBATCH -J {new_folder_name}")
        with open(slurm_path, 'w') as sf:
            sf.write(slurm_text)
        submit = subprocess.run(["sbatch", "lammps_siyuan.slurm"], cwd=new_dir, capture_output=True, text=True)
        if submit.returncode != 0:
            raise RuntimeError(f"提交Slurm作业失败: {new_folder_name}: {submit.stderr}")
        job_line = submit.stdout.strip()
        print(f"Slurm提交输出: {job_line}")
        try:
            job_id = int(job_line.split()[-1])
        except Exception:
            job_id = None
        if job_id is None:
            raise RuntimeError("无法解析Slurm作业ID。")
        print(f"提交的Slurm作业ID: {job_id} （模拟 {new_folder_name}）")
        job_running = True
        while job_running:
            time.sleep(10)
            status = subprocess.run(["squeue", "-j", str(job_id), "-h"], capture_output=True, text=True)
            if status.stdout.strip() == "":
                job_running = False
        print(f"作业 {job_id} 已完成（模拟 {new_folder_name}）。")
        proc_script = os.path.join(work_path, "lammps_output_process.py")
        if not os.path.exists(proc_script):
            raise FileNotFoundError("找不到脚本文件: lammps_output_process.py")
        ret = subprocess.run(["python", proc_script, new_dir], capture_output=True, text=True)
        if ret.returncode != 0:
            print("直接运行输出处理脚本失败，尝试以内联方式执行...")
            with open(proc_script, 'r') as pf:
                proc_code = pf.read()
            proc_code = proc_code.replace('work_path = "$1"', f'work_path = r"{new_dir}"')
            exec(compile(proc_code, proc_script, 'exec'), {})
        else:
            print(f"已处理模拟输出: {new_folder_name}")
    # 本次迭代完成后，统一训练集（包括新数据）和测试集的物种表示
    print("统一训练集（包括新数据）和测试集的物种表示...")
    all_files = [os.path.join(d, "species_list_initial.txt") for d in (initial_train_dirs + all_new_dirs + test_dirs)]
    ret = subprocess.run(["python", fss_script] + all_files, capture_output=True, text=True)
    if ret.returncode != 0:
        print("found_species_subsets 脚本执行失败，尝试以内联方式执行...")
        with open(fss_script, 'r') as ff:
            code_text = ff.read()
        paths_list_str = repr([os.path.join(d, "species_list_initial.txt") for d in (initial_train_dirs + all_new_dirs + test_dirs)])
        code_text = code_text.replace('paths = "$1"', f'paths = {paths_list_str}')
        exec(compile(code_text, fss_script, 'exec'), {})
    else:
        print("物种统一完成。")
    # 更新已使用组合索引集合
    for idx in new_indices:
        used_indices.add(idx)
    # 加载统一后的训练和测试数据，训练新的TCN模型
    train_dirs = initial_train_dirs + all_new_dirs
    train_mats, train_species = load_data(train_dirs)
    test_mats,  test_species  = load_data(test_dirs)
    X_train, Y_train = create_windows(train_mats)
    X_test,  Y_test  = create_windows(test_mats)
    train_loader = DataLoader(TimeSeriesDataset(X_train, Y_train), batch_size=32, shuffle=True)
    test_loader  = DataLoader(TimeSeriesDataset(X_test,  Y_test), batch_size=32, shuffle=False)
    input_dim = X_train.shape[2]
    model = TCNForecast(input_dim, hidden_channels, kernel_size, PRED_LEN).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    print("训练TCN模型（包含新数据的训练集）...")
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_state_dict = None
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"[Train] Epoch {epoch}/{max_epochs}", leave=False)
        for x_batch, y_batch in train_bar:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")
        avg_train_loss = train_loss / len(train_loader)
        model.eval()
        val_loss = 0.0
        val_bar = tqdm(test_loader, desc=f"[Val] Epoch {epoch}/{max_epochs}", leave=False)
        with torch.no_grad():
            for x_batch, y_batch in val_bar:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(x_batch)
                batch_loss = criterion(pred, y_batch).item()
                val_loss += batch_loss
                val_bar.set_postfix(val_loss=f"{batch_loss:.4f}")
        avg_val_loss = val_loss / len(test_loader)
        print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_state_dict = model.state_dict()
        else:
            epochs_no_improve += 1
            print(f"验证集指标未提升，连续{epochs_no_improve}次未提升。")
        if epochs_no_improve >= patience:
            print(f"提前停止模型训练于Epoch {epoch}（验证集超过{patience}轮无改进）。最佳Val Loss: {best_val_loss:.4f}")
            break
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    torch.save(model.state_dict(), os.path.join(work_path, f"tcn_forecast_iter{iteration}.pth"))
    print(f"已保存第{iteration}次迭代的模型参数: tcn_forecast_iter{iteration}.pth")
    # 评估新模型在测试集上的表现并计算目标函数
    model.eval()
    forecast_mats_sel = []
    for mat in test_mats:
        num_s, T = mat.shape
        forecast = np.zeros_like(mat, dtype=float)
        forecast[:, :INPUT_LEN] = mat[:, :INPUT_LEN]
        with torch.no_grad():
            seq = torch.from_numpy(forecast[:, :INPUT_LEN].T).float().unsqueeze(0).to(device)
            for start in range(0, T - INPUT_LEN, PRED_LEN):
                out = model(seq)
                out = out.squeeze(0).cpu().numpy().T
                end = min(start + INPUT_LEN + PRED_LEN, T)
                forecast[:, start+INPUT_LEN:end] = out[:, : (end - (start + INPUT_LEN))]
                next_start = start + PRED_LEN
                seq = torch.from_numpy(forecast[:, next_start: next_start + INPUT_LEN].T).float().unsqueeze(0).to(device)
        forecast_mats_sel.append(forecast)
    all_results = []
    for mat, forecast, species_list in zip(test_mats, forecast_mats_sel, test_species):
        all_results.extend(compute_metrics(mat, forecast, species_list))
    df_results = pd.DataFrame(all_results)
    summary = df_results.mean(numeric_only=True).reset_index()
    summary.columns = ['metric', 'mean']
    dtw_mean = summary[summary['metric'] == 'dtw']['mean'].iloc[0]
    print(f"\n第{iteration}次迭代模型在测试集上的平均指标：")
    print(summary)
    print(f"\n**DTW objective value = {dtw_mean:.3f}** （第{iteration}次迭代，新增加{len(iteration_new_dirs)}个模拟点）\n")
    points_str = ";".join([f"({T},{P},{ratio})" for (T, P, ratio) in new_samples])
    bo_history.append({"iteration": iteration, "dtw_mean": dtw_mean, "points": points_str})
    # 将本次迭代的选择及结果添加到GP训练数据并更新GP模型
    vec = np.zeros(len(combo_to_index))
    for idx in used_indices:
        vec[idx] = 1
    surrogate_X.append(vec)
    surrogate_y.append(dtw_mean)
    X_array = np.array(surrogate_X)
    y_array = np.array(surrogate_y)
    gp.fit(X_array, y_array)
    # 更新早停监测
    if dtw_mean < best_dtw - 1e-6:
        best_dtw = dtw_mean
        no_improve_iter = 0
    else:
        no_improve_iter += 1
        print(f"目标值未改进，连续{no_improve_iter}次BO迭代无显著提升。")
# BO循环结束，保存优化历史记录
history_path = os.path.join(work_path, "bo_history.csv")
df_history = pd.DataFrame(bo_history)
df_history.to_csv(history_path, index=False)
print(f"已将BO优化历史记录保存至 {history_path}")