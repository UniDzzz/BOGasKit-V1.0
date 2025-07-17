import sys
import os
from tqdm import tqdm  # 引入tqdm库
import pandas as pd
import numpy as np
import re
from scipy.integrate import trapz, simps
from scipy.ndimage import gaussian_filter1d
from collections import Counter
from config import  N_Frame, type_dic

# 获取第一个命令行参数
if len(sys.argv) < 2:
    print("Usage: python lammps_output_process.py <work_path>")
    sys.exit(1)
work_path = sys.argv[1]

bondfile_name = "bonds.reaxff"
dumpfile_name = "atominfo.lmp"

### 数据读取 ###
# 读取原子数量
atom_num_path = os.path.join(work_path, bondfile_name)
with open(atom_num_path, "r") as atom_num_file:
    for _ in range(2):
        atom_num_file.readline()
    n_atom = int(atom_num_file.readline().split()[4])

# 读取原子id对应的原子类型
bonds_path = os.path.join(work_path, bondfile_name)
with open(bonds_path, "r") as bonds_file:
    atom_type_dic = {}
    for _ in range(7):  # 跳过前7行
        bonds_file.readline()
    for _ in range(n_atom):
        line = bonds_file.readline().split()
        atom_id = int(line[0])
        atom_type = int(line[1])
        atom_type_dic[atom_id] = atom_type

### 函数定义 ###
#输入原子id lists e.g.[1,3,5,6],对应输出原子类型列表[1,2,2,3]
def identify1(input_list):
    output_list = list(map(lambda x: atom_type_dic[x], input_list))
    return output_list
#输入原子类型lists e.g.[1,2,2,3],输出[Mo,O,O,S] 
def identify2(input_list):
    output_list = list(map(lambda x: type_dic[x],input_list))
    return output_list
#读取输入列表中[Mo,O,O,S],输出分子式为MoO2S,分子式中元素按照type_dic中输入的元素序号排序
def identify3(lists):
    type_lists = []
    for i,j in type_dic.items():
        type_lists.append(j)
    str_o = ''
    for i in type_lists:
        if lists.count(i) == 0:
            str_i=''
        elif lists.count(i) == 1:
            str_i = i #Mo
        elif lists.count(i) > 1:
            str_i = i + str(lists.count(i))
        str_o = str_o + str_i
    return str_o

def preprocess_data():
    ### 主要逻辑 ###
    # 构建每一帧原子间连接字典
    list_N_Frame = [] ####################供模块2调用
    Time_steps = []
    Timestep_path = os.path.join(work_path, bondfile_name)
    list_N_Frame_path =  os.path.join(work_path, bondfile_name)
    with open(list_N_Frame_path, "r") as bonds_file, open(Timestep_path, "r") as timestep_file:
        for i in tqdm(range(N_Frame), desc="正在预处理数据哦，请耐心等待"):  # 使用tqdm添加进度条
            if i == 0:
                pre_line = 7
                timesteps = timestep_file.readline().split()[2]
                for n in range(n_atom+6):
                    timestep_file.readline() #读掉 Timestep 500 这一行下面的6行文字加上n_atom行原子信息。
            else:
                pre_line = 8
                timestep_file.readline()
                timesteps = timestep_file.readline().split()[2]
                for n in range(n_atom+6):
                    timestep_file.readline()
            Time_steps.append(timesteps)
            
            # 读取bonds文件
            for _ in range(pre_line):
                bonds_file.readline()
            dic_per_total = {}
            for _ in range(n_atom):
                line = bonds_file.readline().split()
                lists = [int(i) for i in line if '.' not in i]
                del lists[1:3]
                del lists[-1]
                dic_per_total[lists[0]] = lists[1:]
            list_N_Frame.append(dic_per_total)

    # 构建每一帧分子信息列表，包括团簇信息（每个分子所包含的所有原子id）；分子个数；分子式，并输出产物文件。
    List_N_cluster = []  # 存放所有帧的团簇
    List_N_cluster_Num = []  # 存放所有帧中的分子个数
    List_N_Molecular = []  # 存放所有帧的分子类型
    Dic_N_cluster = []  # 存放每一帧中，每个原子id对应的分子式信息

    species_out_path = os.path.join(work_path, "species.out")

    # 团簇识别和处理
    with open(species_out_path, "w") as speicies_out:
        for step, frame in enumerate(list_N_Frame):
            timesteps = Time_steps[step]
            visited = set()  # 存储已处理过的原子
            List_per_clusters = []  # 存储每一帧的团簇信息
            dic_per_frame = {}  # 存储当前帧中每个原子ID对应的分子式信息
            # 深度优先搜索识别团簇
            for atom in frame:
                if atom not in visited:
                    molecule = []  # 当前团簇的原子列表
                    List_per_clusters.append(molecule)
                    stack = [atom]

                    while stack:
                        current_atom = stack.pop()
                        if current_atom not in visited:
                            molecule.append(current_atom)
                            visited.add(current_atom)
                            for neighbor in frame[current_atom]:
                                if neighbor not in visited:
                                    stack.append(neighbor)

            # 团簇类型识别
            List_per_molecular = [identify3(identify2(identify1(cluster))) for cluster in List_per_clusters]
            # 构建每个原子ID到分子式的映射
            for cluster, molecular in zip(List_per_clusters, List_per_molecular):
                for atom_id in cluster:
                    dic_per_frame[atom_id] = molecular

            # 更新结果存储列表
            List_N_cluster.append(List_per_clusters)
            List_N_cluster_Num.append(len(List_per_clusters))
            List_N_Molecular.append(List_per_molecular)
            Dic_N_cluster.append(dic_per_frame)
            

                # 输出到species.out文件
            Species = {} 
            for product in List_per_molecular:
                Species[product] = Species.get(product,0)+1
            Species_lists = [product for product in Species.keys()]
            Species_counts = [counts for counts in Species.values()]
            Species_counts_str = list(map(lambda x:str(x), Species_counts)) ###把数值变成字符串，才能用于后面写入文件
            speicies_out.write("#"+" "+"Timestep"+"     "+"No_Specs"+"     "+"No_Cluster"+"     "+" ".join(Species_lists) + "\n")
            speicies_out.write(timesteps +"             " +" " + str(len(Species_lists)) + "             "+str(len(List_per_clusters))+"          " +"  ".join(Species_counts_str) +"\n")  

    return  atom_type_dic,list_N_Frame,List_N_Molecular,Dic_N_cluster

atom_type_dic,list_N_Frame,List_N_Molecular,Dic_N_cluster = preprocess_data()

def sepcies_statistical_analysis(List_N_Molecular):
    def generate_all_molecules_matrix(List_N_Molecular):
        """
        生成包含所有分子类型随时间变化的数量矩阵。

        参数:
        - List_N_Molecular: 每一帧中分子类型的嵌套列表。

        返回:
        - all_molecules_matrix: 每种分子随时间的数量变化矩阵。
        - molecules_index: 分子类型到矩阵行索引的映射。
        """
        # 识别出所有出现过的分子种类
        all_molecules = set()
        for frame in List_N_Molecular:
            all_molecules.update(frame)
        molecules_index = {molecule: i for i, molecule in enumerate(all_molecules)}    # 为每种分子创建索引
        all_molecules_matrix = np.zeros((len(all_molecules), len(List_N_Molecular)))    # 初始化矩阵
        for frame_idx, frame in enumerate(List_N_Molecular):    # 填充矩阵
            for molecule in frame:
                all_molecules_matrix[molecules_index[molecule], frame_idx] += 1

        return all_molecules_matrix, molecules_index

    ###对all_molecules_matrix进行平滑处理
    #使用高斯平滑，助于平滑短期波动，突出长期趋势。
    def gaussian_smoothing(matrix, sigma=2):
        smoothed_matrix = np.zeros_like(matrix)
        for row_idx, row in enumerate(matrix):
            smoothed_matrix[row_idx] = gaussian_filter1d(row, sigma=sigma)
        return smoothed_matrix

    #将小于1的值全部处理为0
    def threshold_filter(matrix, threshold):
        # 使用NumPy的where函数将低于阈值的数据点设置为0
        filtered_matrix = np.where(matrix < threshold, 0, matrix)
        return filtered_matrix

    ###定义Species_statistical_info表格
    #定义分子类别
    def assign_group(molecule):
        """
        根据分子的组成，将其归类为包含不同元素组合的类型。

        参数:
        - molecule: 分子式字符串。
        - type_dic: 元素类型的字典，键为元素的类型编号，值为元素符号。

        返回:
        - 分类后的分子类型字符串。
        """
        # 生成元素符号到类型编号的反向映射
        symbol_to_type = {v: k for k, v in type_dic.items()}

        # 识别分子中包含的所有元素类型
        elements = set(re.findall(r'[A-Z][a-z]*', molecule))

        # 生成分子类型字符串
        molecule_type = []
        for symbol in sorted(elements, key=lambda x: symbol_to_type[x]):  # 按type_dic中的顺序排序
            count = len(re.findall(symbol, molecule))
            molecule_type.append(f"{symbol}{count if count > 1 else ''}")

        return ''.join(molecule_type)
    #定义分子时间重心，对数量分布曲线对时间积分，求得面积为一半处对应的时间
    def compute_time_centroids(matrix):
        centroids = []
        for row in matrix:
            total_quantity = np.sum(row)
            half_quantity = total_quantity / 2
            accumulated_quantity = 0
            centroid_time = 0
            for idx, quantity in enumerate(row):
                accumulated_quantity += quantity
                if accumulated_quantity >= half_quantity:
                    centroid_time = idx
                    break
            centroids.append(centroid_time)
        return centroids
    #定义分子数量积分稳定性权重，即数量随时间演变曲线的面积
    def compute_quantity_integration_stability(matrix):
        quantity_integration_stability = []
        for row in matrix:
            y = [i for i in row]
            x = np.linspace(1, len(y), len(y))  
            # 使用辛普森规则进行积分
            area_simps = simps(y, x)
            quantity_integration_stability.append(area_simps)
        return quantity_integration_stability

    #定义分子数量均值稳定性权重，即数量随时间演变曲线的均值
    def compute_quantity_average_stability(matrix):
        quantity_average_stability = []
        for row in matrix:
            a = sum(row)
            b= np.count_nonzero(row)
            if b == 0:
                quantity_average_stability.append(0)
            else:
                quantity_average_stability.append(a/b)
        return quantity_average_stability

    # 创建Species_statistical_info表格
    def Species_statistical_info_df(matrix):
        df = pd.DataFrame({
            'Species_name':list(all_molecule_indices.keys()),
            'Integration_stability':compute_quantity_integration_stability(matrix),
            'Average_stability': compute_quantity_average_stability(matrix),
            'Time Centroid':compute_time_centroids(matrix),
            'Group': [assign_group(i) for i in list(all_molecule_indices.keys())]
        })

        return df
    #创建过滤Species_statistical_info的函数，选择稳定性占比为设定阈值以内的分子，该功能选择性使用。
    def filter_top_percent_within_group(df, top_n_percent):
        """
        对于每种"Group"中，该Group中的分子的Integration_stability权重从大到小排序，
        保留前top_n_percent个数的分子，向下取整。

        参数:
        - df: 包含分子统计信息的DataFrame。
        - top_n_percent: 保留每个组顶部百分比的分子，值范围为0到1。

        返回:
        - 筛选后的DataFrame。
        """
        def filter_group(group_df):
            # 计算每个组内应保留的分子数量,个数向下取整，抹零
            n_to_keep = int(len(group_df) * top_n_percent)
            # 如果n_to_keep为0但组内有数据，保留至少一个分子
            #n_to_keep = max(n_to_keep, 1)
            # 按Integration_stability降序排序并保留前n_to_keep个分子
            return group_df.sort_values(by="Integration_stability", ascending=False).head(n_to_keep)

        # 对DataFrame按Group进行分组，并应用筛选规则
        filtered_df = df.groupby('Group').apply(filter_group).reset_index(drop=True)
        return filtered_df

    # 使用函数处理List_N_Molecular
    all_molecules_matrix, all_molecule_indices = generate_all_molecules_matrix(List_N_Molecular)############################################
    gs_mo_matrix = gaussian_smoothing(all_molecules_matrix, sigma=2)#################
    all_molecules_matrix_smooth = threshold_filter(gs_mo_matrix, threshold=1)########################################################
    #生成Species_statistical_info_df,并进行排序处理,输出Species_statistical_info.xlsx文件
    info_path = os.path.join(work_path, "Species_statistical_info.xlsx")
    info_filter_path = os.path.join(work_path, "Species_statistical_info_filter.xlsx")
    
    species_statistical_info_df = Species_statistical_info_df(all_molecules_matrix_smooth)
    species_statistical_info_df = species_statistical_info_df.sort_values(by=["Group", "Average_stability"], ascending=[True, False]).reset_index(drop=True)
    species_statistical_info_df_filter = species_statistical_info_df[species_statistical_info_df['Average_stability'] > 2.11]
    species_statistical_info_df_filter = filter_top_percent_within_group(species_statistical_info_df_filter,1) #该df中存放了所有物种过滤后的信息，包括所有元素
    if not os.path.exists(info_path):
        species_statistical_info_df.to_excel(info_path, index=False)
    else:
        print(f"{info_path} 已存在，跳过写入。")

    if not os.path.exists(info_filter_path):
        species_statistical_info_df_filter.to_excel(info_filter_path, index=False)
    else:
        print(f"{info_filter_path} 已存在，跳过写入。")

    return species_statistical_info_df, species_statistical_info_df_filter

## 3.1 输出目标元素的状态跟踪文件：state_trace_data.csv（去除噪声分子版本）,反应网络基于该文件进行分析
###处理Dic_N_cluster,函数输入element_type = 1 ，该数值为type_dic中的元素对应的数字
element_type = 1 #type_dic中的元素对应的数字

def capture_target_atom_track_notclean(element_type,atom_type_dic,Dic_N_cluster):

    def capture_target_atom_id(element_type,atom_type_dic):
        Goal_atom_list = []
        for x,y in atom_type_dic.items():
            if y == element_type:
                Goal_atom_list.append(x)
        return Goal_atom_list
    target_atom_id_list = capture_target_atom_id(element_type,atom_type_dic)

    # 检查文件是否存在
    if os.path.exists(os.path.join(work_path,'state_trace_data.csv')):
        print("Hello, state_trace_data.csv have existed")
    else:
        total_frame_result = [] #用来存放所有目标原子的所有中间状态，该列表将包含长度为len(target_atom_id_list)个小list,每个小List包含N_Frame个分子式。
        for atom in tqdm(target_atom_id_list, desc="文件正在写入，耐心等待哦"):
        #for atom in target_atom_id_list: # 遍历每个目标原子
            result=[] # 创建一个空的list
            for i in range(len(Dic_N_cluster)): # 遍历每个帧
                molecular = Dic_N_cluster[i][int(atom)]
                result.append(molecular)
            total_frame_result.append(result)

        total_frame_result_df = pd.DataFrame(total_frame_result)
        total_frame_result_df.to_csv(os.path.join(work_path,'state_trace_data.csv'),index=False)

def capture_target_atom_track_clean(element_type,atom_type_dic,Dic_N_cluster,List_N_Molecular):#过滤掉Spcies_name_noise中的噪声分子，即如果某状态为噪声分子，则该状态取上一个状态的值，如果第一个状态即为噪声分子，则第一个状态可以填该噪声分子。允许噪声进入表格
    a,b = sepcies_statistical_analysis(List_N_Molecular)
    Spcies_name_filter = b['Species_name'].tolist()

    def capture_target_atom_id(element_type,atom_type_dic):
        Goal_atom_list = []
        for x,y in atom_type_dic.items():
            if y == element_type:
                Goal_atom_list.append(x)
        return Goal_atom_list
    target_atom_id_list = capture_target_atom_id(element_type,atom_type_dic)
    # 检查文件是否存在
    if os.path.exists(os.path.join(work_path,'state_trace_data_clean.csv')):
        print("Hello, state_trace_data_clean.csv have existed")
    else:
        total_frame_result = [] 
        for atom in tqdm(target_atom_id_list, desc="文件正在写入，耐心等待哦"):
        #for atom in target_atom_id_list: # 遍历每个目标原子
            result=[] # 创建一个空的list
            previous_molecular = None
            for frame in Dic_N_cluster: #遍历每个帧
                molecular = frame[int(atom)]
                if molecular in Spcies_name_filter:
                    result.append(molecular)
                    previous_molecular = molecular
                else: ###这个写法是运行存在噪声分子的行，该行后续也可能出现噪声分子；如果不是噪声分子开头，整行就不会存在噪声分子。
                    if previous_molecular is None:
                        result.append(molecular)
                    else:
                        result.append(previous_molecular)
            total_frame_result.append(result)
        
        total_frame_result_df = pd.DataFrame(total_frame_result)
        total_frame_result_df.to_csv(os.path.join(work_path,'state_trace_data_clean.csv'),index=False)

def capture_target_atom_track_filter(element_type,atom_type_dic,Dic_N_cluster,List_N_Molecular):#过滤掉Spcies_name_noise中的噪声分子，即如果某状态为噪声分子，则该状态取上一个状态的值，如果第一个状态即为噪声分子，则第一个状态可以填该噪声分子。允许噪声进入表格
    a,b = sepcies_statistical_analysis(List_N_Molecular)
    Spcies_name_filter = b['Species_name'].tolist()

    def capture_target_atom_id(element_type,atom_type_dic):
        Goal_atom_list = []
        for x,y in atom_type_dic.items():
            if y == element_type:
                Goal_atom_list.append(x)
        return Goal_atom_list
    target_atom_id_list = capture_target_atom_id(element_type,atom_type_dic)
    # 检查文件是否存在
    if os.path.exists(os.path.join(work_path,'state_trace_data_filter.csv')):
        print("Hello, state_trace_data_filter.csv have existed")
    else:
        total_frame_result = [] 
        for atom in tqdm(target_atom_id_list, desc="文件正在写入，耐心等待哦"):
            result = []  # 创建一个空的list
            previous_molecular = None
            first_frame = True  # 新增一个变量来标记是否是第一帧
            for frame in Dic_N_cluster:  # 遍历每个帧
                molecular = frame[int(atom)]
                if molecular in Spcies_name_filter:
                    result.append(molecular)
                    previous_molecular = molecular
                    first_frame = False  # 一旦处理了第一帧，就将此变量设为False
                else:
                    if first_frame:  # 如果是第一帧且为噪声分子
                        break  # 直接跳出循环，不再追踪此原子
                    else:
                        if previous_molecular is not None:
                            result.append(previous_molecular)
                        # 如果第一个状态就是噪声，这里不会执行到，因为已经在上面的if first_frame中break了
            if not first_frame:  # 如果处理了至少一帧（即这不是个完全跳过的原子）
                total_frame_result.append(result)
        total_frame_result_df = pd.DataFrame(total_frame_result)
        total_frame_result_df.to_csv(os.path.join(work_path,'state_trace_data_filter.csv'),index=False)

element_type = 1
capture_target_atom_track_filter(element_type,atom_type_dic,Dic_N_cluster,List_N_Molecular)

input_file = os.path.join(work_path,'state_trace_data_filter.csv')
output_file = os.path.join(work_path,'clean_state_trace_data_filter.csv')

# 根据实际情况调整 sep 参数（如果是逗号分隔则 sep=','）
# header=None 表示文件中没有行可以作为列名，全部作为数据读取
df = pd.read_csv(input_file, sep=',', header=None)

# df 的第一行是帧数，后续行才是分子状态
# 不需要帧信息列名，不写入第一行到新表，只对后续行进行处理
processed_rows = []

# 遍历数据的第二行（索引 1）开始的每一行进行处理
for idx, row in df.iloc[1:].iterrows():
    # row 是一个 Series，其中 values 为当前行的所有分子状态（30000 列）
    states = row.values  
    # 将其转换为可修改的 list
    updated_states = list(states)
    
    # 从第二个分子状态（下标 1）开始，直到倒数第二个分子状态（下标 len-2）
    for i in range(1, len(updated_states) - 1):
        # 如果前后两个分子状态相同，且与当前状态不同，则将当前状态更新为和前后一致 !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!请阅读
        if updated_states[i-1] == updated_states[i+1] and updated_states[i] != updated_states[i-1]:
            updated_states[i] = updated_states[i-1]
    
    # 将处理过的结果保存到列表中
    processed_rows.append(updated_states)

# 将处理后的结果转换为 DataFrame，并写入 csv 文件
processed_df = pd.DataFrame(processed_rows)
processed_df.to_csv(output_file, sep=',', header=False, index=False)

####4.继续处理clean_state_trace_data_filter.csv数据################
df = pd.read_csv(output_file)

# 跳过第一行（列名），从第二行开始处理
data_rows = df.iloc[1:].values

print(f"数据维度: {data_rows.shape}")

# 获取所有unique的分子状态
all_states = set()
for row in data_rows:
    for state in row:
        if pd.notna(state):  # 排除NaN值
            all_states.add(str(state).strip())

species_list = sorted(list(all_states))
num_species = len(species_list)
num_frames = data_rows.shape[1]  # 应该是30000

# 创建物种到索引的映射
species_to_idx = {species: idx for idx, species in enumerate(species_list)}

# 初始化结果矩阵 (物种数 × 时间帧数)
species_time_matrix = np.zeros((num_species, num_frames), dtype=int)

# 统计每个时间帧下每种分子状态的数量
for frame_idx in range(num_frames):
    if frame_idx % 5000 == 0:
        print(f"处理进度: {frame_idx}/{num_frames}")
    
    # 获取当前时间帧所有原子的状态
    frame_states = []
    for row_idx in range(data_rows.shape[0]):
        state = data_rows[row_idx, frame_idx]
        if pd.notna(state):
            frame_states.append(str(state).strip())
    
    # 统计当前帧每种状态的数量
    state_counts = Counter(frame_states)
    
    # 更新矩阵
    for species, count in state_counts.items():
        if species in species_to_idx:
            species_time_matrix[species_to_idx[species], frame_idx] = count

# 保存结果到相同文件夹
output_dir = os.path.dirname(work_path)

# 保存species_time_matrix为.npy文件
matrix_file = os.path.join(output_dir, 'species_time_matrix_initial.npy')
np.save(matrix_file, species_time_matrix)

# 同时保存物种列表，方便后续使用
species_file = os.path.join(output_dir, 'species_list_initial.txt')
with open(species_file, 'w') as f:
    for species in species_list:
        f.write(f"{species}\n")

print(f"成功处理并保存文件")
print(f"矩阵维度: {species_time_matrix.shape}")
print(f"保存位置: {matrix_file}")

####################################################################species_time_matrix_initial.npy############
# 最后部分的修复代码
if os.path.exists(output_file):
    try:
        # 读取CSV文件
        df = pd.read_csv(output_file)
        # 跳过第一行（列名），从第二行开始处理
        data_rows = df.iloc[1:].values
        
        print(f"数据维度: {data_rows.shape}")
        
        # 获取所有unique的分子状态
        all_states = set()
        for row in data_rows:
            for state in row:
                if pd.notna(state):  # 排除NaN值
                    all_states.add(str(state).strip())
        
        species_list = sorted(list(all_states))
        num_species = len(species_list)
        num_frames = data_rows.shape[1]  # 应该是30000
        
        print(f"发现 {num_species} 种不同的分子状态")
        print(f"时间帧数: {num_frames}")
        
        # 创建物种到索引的映射
        species_to_idx = {species: idx for idx, species in enumerate(species_list)}
        
        # 初始化结果矩阵 (物种数 × 时间帧数)
        species_time_matrix = np.zeros((num_species, num_frames), dtype=int)
        
        # 统计每个时间帧下每种分子状态的数量
        for frame_idx in range(num_frames):
            if frame_idx % 5000 == 0:
                print(f"处理进度: {frame_idx}/{num_frames}")
            
            # 获取当前时间帧所有原子的状态
            frame_states = []
            for row_idx in range(data_rows.shape[0]):
                state = data_rows[row_idx, frame_idx]
                if pd.notna(state):
                    frame_states.append(str(state).strip())
            
            # 统计当前帧每种状态的数量
            state_counts = Counter(frame_states)
            
            # 更新矩阵
            for species, count in state_counts.items():
                if species in species_to_idx:
                    species_time_matrix[species_to_idx[species], frame_idx] = count
        
        # 保存结果到相同文件夹
        output_dir = os.path.dirname(output_file)
        
        # 保存species_time_matrix为.npy文件
        matrix_file = os.path.join(output_dir, 'species_time_matrix_initial.npy')
        np.save(matrix_file, species_time_matrix)
        
        # 同时保存物种列表，方便后续使用
        species_file = os.path.join(output_dir, 'species_list_initial.txt')
        with open(species_file, 'w') as f:
            for species in species_list:
                f.write(f"{species}\n")
        
        print(f"成功处理并保存文件")
        print(f"矩阵维度: {species_time_matrix.shape}")
        print(f"保存位置: {matrix_file}")
        
    except Exception as e:
        print(f"处理文件 {output_file} 时出错: {e}")
else:
    print(f"文件不存在: {output_file}")