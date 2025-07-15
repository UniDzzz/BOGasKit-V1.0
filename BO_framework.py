from config import BO_initial_point, work_path, INPUT_LEN,PRED_LEN,STRIDE
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import math
from tqdm import tqdm
import pandas as pd
from numba import njit




######################################读取BO优化的初始点########################### 

#步骤1:已从config导入并加载初始数据点BO_initial_point。数据解释：BO_initial_point = {[[1100,2,1/15],[1100,3,1/17.5]]:873.892937,[[1100,2,1/15],[1100,3,1/17.5],[1200,2,1/17.5],[1200,3,1/20]]:868.440703,[[1100,2,1/15],[1100,3,1/17.5],[1200,2,1/17.5],[1200,3,1/20],[1300,2,1/20],[1300,3,1/22.5]]:830.242814}
#初始点放入字典，其中有三组键-值对。第一组为[1100,2,1/15],[1100,3,1/17.5]]:873.892937，表示有两次MD模拟（两次的模拟条件分别为温度1100K，初始压强2atm，初始原料比Mo3O9/S2 = 1/15和温度1100K，初始压强3atm，初始原料比Mo3O9/S2 = 1/17.5）的模拟数据经过处理后作为机器学习模型的训练集，模型训练结束后的dtw评价指标为873.892937；第二组数据为[[1100,2,1/15],[1100,3,1/17.5],[1200,2,1/17.5],[1200,3,1/20]]:868.440703，表示在第一组的两次MD模拟基础上，又增加了两次模拟的数据，分别为[1200,2,1/17.5]和[1200,3,1/20]，此时，训练集一共包含4组MD模拟处理后的数据作为训练集，模型训练结束后的dtw评价指标为868.440703。第三组同理，经过进一步扩充训练集，模型的dtw数值进一步下降，表示模型效果变得更好。

#步骤2:建立BO模型框架

#步骤3:通过初始点，构建高斯过程代理模型，变量包括3个维度，及温度，初始压强，原料比例。

#步骤4:通过采集函数，采集新的模拟点：其中温度的范围为1100K-1500K，初始压强范围为2atm-5atm，原料比例范围为1/25-1/15。我希望将每个范围均匀离散为9个水平值，比如温度均匀离散为1100,1150,1200,1250,1300,1350,1400,1450,1500K,初始压强和原料比例同理进行均匀离散，这样创建了一个8*8*8=512维度的参数空间里进行选点。可以一次选m个点,m可以由我自定义。

#步骤5:创建相应的lammps模拟文件夹并修改lammps的输入文件对应参数位置，使其满足采集函数选择的新点。然后提交任务到集群。
#说明：
#a.创建文件夹的位置为work_path/Total_data。名称形如1100K_2atm_1per15，表示该文件夹中执行的lammps模拟初始温度为1100K,2atm,Mo3O9/S2分子数量比=1/15;目前我已经有6次模拟的结果作为训练集数据，其绝对路径分别为：work_path/Total_data/1100K_2atm_1per15; work_path/Total_data/1100K_3atm_1per17.5; work_path/Total_data/1200K_2atm_1per17.5; work_path/Total_data/1200K_3atm_1per20; work_path/Total_data/1300K_2atm_1per20; work_path/Total_data/1300K_3atm_1per22.5；
#b.将Lammps模拟需要的输入文件拷贝到刚刚创建的新文件夹中，输入文件模板放置在work_path/lammps_input_file/中，一共包括ffield.reax.Mo_Al_O_S，in.MoO3S，lammps_siyuan.slurm，Mo3O9.dat和S2.dat五个文件，需要将其全部拷贝至根据采集函数采点并创建的文件夹中；
#c.根据刚才采集函数采集到的初始条件，修改in.MoO3S文件中对应行中的控制参数。具体而言：如果采点温度为1250K,则需要将in.MoO3S文件中“velocity all create 1100.0 87287 rot yes dist gaussian”语句和“fix 2 all nvt temp 1100 1100 20” 语句中的1100全部替换为1350; 然后将“create_atoms 0 random 2250 1234 box mol m2 777 units box”语句中的2250数值根据原料比例进行替换，比如采点比例为1/20，那么需要将这里的2250替换为3000(150*20=3000),这是因为体系中Mo3O9分子的数量保持不变，所以只需要根据比例修改S2分子的数量，注意要四舍五入保持整数；然后修改语句"region  box block 0 564 0 564 0 564 units box"中的三个564数值，修改方法是：通过理想气体状态方程计算符合该温度压强下的box体积，然后开立方根求得边长，然后替换掉这里的三个564数值。举例，比如采点压强为2atm,计算方法如下
#####################################################
#N = 3150 （3000+150） # number of total molecules
#T = 1350  # temperature in K
#kB = 1.380649e-23  # Boltzmann constant in J/K
# Box dimensions in meters
#x = y = z = length
#P_atm = P_pa / 101325
# Compute pressure in Pascals
#(length**3) = N * kB * T / P_pa 
#从而求得length,并且转换单位 (m to Å)
#将计算得到的length四舍五入保留整数，替换掉原句
#####################################################
#然后通过命令sbatch work_path/Total_data/该新建文件夹名称/lammps_siyuan.slurm， 提交计算任务；如果一次性采点多个，则创建多个文件夹并对每个文件夹中的in文件进行相应修改，然后提交任务

#步骤6：监控Lammps任务是否计算完成。一旦计算完成，则会在文件夹中出现log.lammps文件。然后运行lammps_output_process.py脚本，注意需要将路径“work_path/Total_data/该新建文件夹名称/”传递给该脚本，因为需要分析的Lammps输出文件都产生在该路径下。我在lammps_output_process.py脚本脚本中通过work_path = "$1"来接受变量的传入。如果这种 方式不对请告诉我正确的方式。

#步骤7：等待lammps_output_process.py运行结束，会在对应文件夹中产生species_time_matrix_initial.npy文件。然后将新模拟的数据与初始存在的数据进行整合，更新所有训练集数据路径列表paths=['work_path/Total_data/1100K_2atm_1per15', 'work_path/Total_data/1100K_3atm_1per17.5', 'work_path/Total_data/1200K_2atm_1per17.5', 'work_path/Total_data/1200K_3atm_1per20', 'work_path/Total_data/1300K_2atm_1per20', 'work_path/Total_data/1300K_3atm_1per22.5','work_path/Total_data/新采点的文件夹名称',......] ，需要注意的是，我已经有了8组模拟的数据作为测试集，路径分别为'work_path/Total_data/Test_Data/1100K_2atm_1per25'，'work_path/Total_data/Test_Data/1100K_5atm_1per20'，'work_path/Total_data/Test_Data/1100K_6atm_1per17.5'，'work_path/Total_data/Test_Data/1200K_4atm_1per15'，'work_path/Total_data/Test_Data/1200K_4atm_1per25'，'work_path/Total_data/Test_Data/1200K_5atm_1per22.5'，'work_path/Total_data/Test_Data/1500K_2atm_1per17.5'，'work_path/Total_data/Test_Data/1500K_5atm_1per22.5'，不需要为测试集补充新的数据,一直靠这些数据测试即可。

#步骤8：运行found_species_subsets.py代码，根据所有路径下（所有的训练集路径和测试集路径）的species_time_matrix_initial.npy和species_list_initial.txt文件，确定所有模拟中的真子集物种，执行完found_species_subsets.py代码后，会在所有路径下产生species_list.txt和species_time_matrix.npy文件。后续的模型训练和测试都是基于各个路径下的species_time_matrix.npy数据。注意需要将所有训练集和测试集路径变量需要传给found_species_subsets.py脚本，我已经在found_species_subsets.py中书写了paths = "$1"代码用于接收变量。

#步骤9：根据更新后的训练集数据，训练TCN模型，训练结束后，评估模型得到dtw数值。划分数据集，训练模型，以及模型评估代码如下：

####################数据集划分部分####################################################################################
# 1. 配置路径：根据原始数据以及新采点的配置

dirs = [
    'work_path/Total_data/1100K_2atm_1per15',
    'work_path/Total_data/1100K_3atm_1per17.5',
    'work_path/Total_data/1200K_2atm_1per17.5',
    'work_path/Total_data/1200K_3atm_1per20',
    'work_path/Total_data/1300K_2atm_1per20',
    'work_path/Total_data/1300K_3atm_1per22.5',
    'work_path/Total_data/新采点的文件夹名称',
    ......

    'work_path/Total_data/Test_Data/1500K_5atm_1per22.5/',
    'work_path/Total_data/Test_Data/1500K_2atm_1per17.5/',
    'work_path/Total_data/Test_Data/1200K_5atm_1per22.5/',
    'work_path/Total_data/Test_Data/1200K_4atm_1per25/',
    'work_path/Total_data/Test_Data/1200K_4atm_1per15/',
    'work_path/Total_data/Test_Data/1100K_2atm_1per25/',
    'work_path/Total_data/Test_Data/1100K_5atm_1per20/',
    'work_path/Total_data/Test_Data/1100K_6atm_1per17.5/',

] 

# 2. 划分训练集和测试集
train_dirs = dirs[:-8]  # 前面的所有模拟
test_dirs  = dirs[-8:]  # 后 8 个 测试集模拟


# 3. 加载 species_time_matrix.npy 和 species_list.txt

def load_data(dir_list, max_frames=1000):
    mats = []
    species_lists = []
    for d in dir_list:
        mat_path = os.path.join(d, 'species_time_matrix.npy')
        list_path = os.path.join(d, 'species_list.txt')
        if not os.path.exists(mat_path) or not os.path.exists(list_path):
            raise FileNotFoundError(f"未找到 {mat_path} 或 {list_path}")
        mat = np.load(mat_path)  # shape: (num_species, total_frames)
        mats.append(mat[:, :max_frames])   # 只保留前 15000 帧
        with open(list_path, 'r') as f:
            species_lists.append([line.strip() for line in f if line.strip()])
    return mats, species_lists

train_mats, train_species = load_data(train_dirs)
test_mats,  test_species  = load_data(test_dirs)

# 4. 生成滑动窗口数据
# INPUT_LEN = 100
# PRED_LEN  = 300
# STRIDE    = 50

def create_windows(matrices, input_len=INPUT_LEN, pred_len=PRED_LEN, stride=STRIDE):
    X_list, Y_list = [], []
    for mat in matrices:
        num_species, T = mat.shape
        for start in range(0, T - input_len - pred_len + 1, stride):
            x = mat[:, start: start + input_len]         # (num_species, input_len)
            y = mat[:, start + input_len: start + input_len + pred_len]
            X_list.append(x.T)  # (seq_len, num_species)
            Y_list.append(y.T)  # (pred_len, num_species)
    return np.stack(X_list), np.stack(Y_list)

X_train, Y_train = create_windows(train_mats)
X_test,  Y_test  = create_windows(test_mats)


# 5. 构建 PyTorch Dataset
class TimeSeriesDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

train_loader = DataLoader(TimeSeriesDataset(X_train, Y_train), batch_size=32, shuffle=True) 
test_loader  = DataLoader(TimeSeriesDataset(X_test,  Y_test), batch_size=32)

#####################################################模型框架部分##############################################
class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=padding, dilation=dilation)
        )
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(out_ch, out_ch, kernel_size, stride=stride,
                      padding=padding, dilation=dilation)
        )
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.relu1, self.dropout1,
                                 self.conv2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, in_ch, seq_len)
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        # Crop out to match res length in case padding caused mismatch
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
            padding = (kernel_size-1) * dilation  # original padding
            layers += [TemporalBlock(in_ch, out_ch, kernel_size, stride=1,
                                     dilation=dilation,
                                     padding=padding,
                                     dropout=dropout)]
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
    def forward(self, x):  # x: (batch, seq_len, input_dim)
        x = x.transpose(1,2)  # to (batch, input_dim, seq_len)
        y = self.tcn(x)       # (batch, hidden, seq_len)
        out = y[:, :, -1]     # last time step
        pred = self.linear(out)  # (batch, input_dim*pred_len)
        return pred.view(-1, self.pred_len, self.input_dim)

#####################################################模型训练部分##############################################
# —————————— 7. 实例化 TCN + 优化器 + 调度器 + 早停 ——————————
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 模型、损失、优化器
input_dim       = X_train.shape[2]
hidden_channels = [64,64,64]
kernel_size     = 3
model           = TCNForecast(input_dim, hidden_channels, kernel_size, PRED_LEN).to(device)
optimizer       = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion       = nn.MSELoss()

# 学习率调度器：当验证 loss 停滞时减半
from torch.optim.lr_scheduler import ReduceLROnPlateau
scheduler = ReduceLROnPlateau(optimizer,
                              mode='min',
                              factor=0.5,
                              patience=5,
                              verbose=True)

# 早停设置
max_epochs        = 200
patience          = 10 #早停 (patience = 5) 会在验证损失连续 5 次无提升时提前终止训练，避免过拟合和不必要的计算。
best_val_loss     = float('inf')
epochs_no_improve = 0
best_state_dict   = None

# —————————— 8. 训练 & 验证 循环 ——————————
for epoch in range(1, max_epochs+1):
    # —— 训练 —— #
    model.train()
    train_loss = 0.0
    train_bar = tqdm(train_loader, desc=f"[Train] Epoch {epoch}/{max_epochs}")
    for x_batch, y_batch in train_bar:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_train_loss = train_loss / len(train_loader)

    # —— 验证 —— #
    model.eval()
    val_loss = 0.0
    val_bar = tqdm(test_loader, desc=f"[ Val ] Epoch {epoch}/{max_epochs}")
    with torch.no_grad():
        for x_batch, y_batch in val_bar:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            pred = model(x_batch)
            batch_loss = criterion(pred, y_batch).item()
            val_loss += batch_loss
            val_bar.set_postfix(val_loss=f"{batch_loss:.4f}")

    avg_val_loss = val_loss / len(test_loader)
    print(f"Epoch {epoch}/{max_epochs} → Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # 更新学习率调度器
    scheduler.step(avg_val_loss)

    # 早停判断
    if avg_val_loss + 1e-6 < best_val_loss:
        best_val_loss     = avg_val_loss
        epochs_no_improve = 0
        best_state_dict   = model.state_dict()
    else:
        epochs_no_improve += 1
        print(f"No improvement for {epochs_no_improve} epochs.")

    if epochs_no_improve >= patience:
        print(f"Early stopping at epoch {epoch}. Best Val Loss: {best_val_loss:.4f}")
        break

# —————————— 9. 保存最佳模型 ——————————
model.load_state_dict(best_state_dict)
torch.save(model, "tcn_forecast.pth") #可以帮我修改命名方式，能够保存所有贝叶斯优化流程中最好的模型，删除之前没用的模型。

#####################################################模型评估部分##############################################
# —— 参数区：指定要评估的测试样本索引 —— #
# 你可以写单个索引、列表，或通过 range/slice 生成列表
selected_ids = list(range(len(test_mats)))  # 评估所有

# 固定设置
# INPUT_LEN = 100
# PRED_LEN  = 300

# —— 1. 统一 Device & 加载模型 —— #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = 'tcn_forecast.pth'
# 用 map_location 保证把权重加载到正确 device
model = torch.load(model_path, map_location=device)
model.to(device)
model.eval()

# —— 2. 选子集 —— #
test_mats_sel    = [test_mats[i]    for i in selected_ids]
test_species_sel = [test_species[i] for i in selected_ids]

# —— 3. 递归预测 —— #
forecast_mats_sel = []
for mat in test_mats_sel:
    num_s, T = mat.shape
    forecast = np.zeros_like(mat, float)
    forecast[:, :INPUT_LEN] = mat[:, :INPUT_LEN]

    with torch.no_grad():
        # 初始输入序列，注意 to(device)
        seq = torch.from_numpy(forecast[:, :INPUT_LEN].T).float().unsqueeze(0).to(device)
        for s in range(0, T - INPUT_LEN, PRED_LEN):
            out = model(seq)                      # 预测 (1, PRED_LEN, num_s)
            out = out.squeeze(0).cpu().numpy().T  # 回到 CPU、转成 (num_s, pred_len)

            end = min(s + INPUT_LEN + PRED_LEN, T)
            forecast[:, s+INPUT_LEN:end] = out[:, :end - (s + INPUT_LEN)]

            # 构造下一个 window，注意 to(device)
            nxt = forecast[:, s+PRED_LEN : s+PRED_LEN+INPUT_LEN]
            seq = torch.from_numpy(nxt.T).float().unsqueeze(0).to(device)

    forecast_mats_sel.append(forecast)


# —— 4. 加速 DTW —— #
@njit
def dtw_distance_numba(a, b):
    n, m = a.shape[0], b.shape[0]
    DTW = np.full((n+1, m+1), np.inf)
    DTW[0,0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = abs(a[i-1] - b[j-1])
            dp = DTW[i-1, j]
            if DTW[i, j-1] < dp: dp = DTW[i, j-1]
            if DTW[i-1, j-1] < dp: dp = DTW[i-1, j-1]
            DTW[i, j] = cost + dp
    return DTW[n, m]

# 预热编译
_ = dtw_distance_numba(np.array([0.]), np.array([0.]))

# —— 5. 向量化指标计算 —— #
def compute_metrics(mat, forecast, species_list):
    x, y = mat, forecast
    num_s, T = x.shape

    # 分段索引：确保不会越界
    st_s, ed_s = 0, min(500, T)
    st_m, ed_m = ed_s, min(1000, T)
    st_l, ed_l = ed_m, T

    diff = x - y
    # 分段 MSE/MAE/SMAPE
    def safe_mean(arr, axis):
        return np.nanmean(arr, axis=axis)  # 避免空切片

    short_MSE = safe_mean(diff[:, st_s:ed_s]**2, axis=1)
    med_MSE   = safe_mean(diff[:, st_m:ed_m]**2, axis=1)
    long_MSE  = safe_mean(diff[:, st_l:ed_l]**2, axis=1)
    short_MAE = safe_mean(np.abs(diff[:, st_s:ed_s]), axis=1)
    med_MAE   = safe_mean(np.abs(diff[:, st_m:ed_m]), axis=1)
    long_MAE  = safe_mean(np.abs(diff[:, st_l:ed_l]), axis=1)
    eps = 1e-6
    def smape(a,b):
        return 100 * np.nanmean(2 * np.abs(a-b) / (np.abs(a)+np.abs(b)+eps), axis=1)
    short_SMAPE = smape(x[:, st_s:ed_s], y[:, st_s:ed_s])
    med_SMAPE   = smape(x[:, st_m:ed_m], y[:, st_m:ed_m])
    long_SMAPE  = smape(x[:, st_l:ed_l], y[:, st_l:ed_l])

    # Pearson 相关 & R²
    mean_x = np.mean(x, axis=1)
    mean_y = np.mean(y, axis=1)
    cov = np.mean((x-mean_x[:,None]) * (y-mean_y[:,None]), axis=1)
    std_x = np.std(x, axis=1)
    std_y = np.std(y, axis=1)
    pearson = cov / (std_x * std_y + eps)
    SSE = np.mean((y - x)**2, axis=1)
    var = np.mean((x - mean_x[:,None])**2, axis=1)
    r2  = 1 - SSE / (var + eps)

    # 斜率 MAE
    w = 10
    st_slope = (x[:, w:] - x[:, :-w]) / w
    sp_slope = (y[:, w:] - y[:, :-w]) / w
    slope_mae = np.nanmean(np.abs(st_slope - sp_slope), axis=1)

    # DTW：下采样到 max_len=200
    dtw_vals = np.empty(num_s)
    max_len = 200
    for i in range(num_s):
        a, b = x[i], y[i]
        step = max(1, a.shape[0] // max_len)
        dtw_vals[i] = dtw_distance_numba(a[::step], b[::step])

    # 组装
    rows = []
    for i, name in enumerate(species_list):
        rows.append({
            'species':     name,
            'pearson_corr':pearson[i],
            'r2':          r2[i],
            'dtw':         dtw_vals[i],
            'slope_mae':   slope_mae[i],
            'short_MSE':   short_MSE[i],
            'med_MSE':     med_MSE[i],
            'long_MSE':    long_MSE[i],
            'short_MAE':   short_MAE[i],
            'med_MAE':     med_MAE[i],
            'long_MAE':    long_MAE[i],
            'short_SMAPE': short_SMAPE[i],
            'med_SMAPE':   med_SMAPE[i],
            'long_SMAPE':  long_SMAPE[i],
        })
    return rows

# —— 6. 汇总 —— #
results = []
for mat, forecast, species in zip(test_mats_sel, forecast_mats_sel, test_species_sel):
    results.extend(compute_metrics(mat, forecast, species))

df = pd.DataFrame(results)
summary = df.mean(numeric_only=True).reset_index()
summary.columns = ['metric','mean']

#保存该模型的dtw数值


#步骤10：提取新模型的dtw数值，根据新采点的反应条件和新训练后模型的dtw数值，重新优化高斯过程代理模型。

#步骤11：然后重复步骤4-8的内容，运行k次之后判断dtw数值是否收敛，k值可以自定义。


#补充说明，代码中涉及的所有python脚本路径为都在work_path路径下，即work_path/config.py, work_path/found_species_subsets.py, work_path/lammps_output_process.py。






















