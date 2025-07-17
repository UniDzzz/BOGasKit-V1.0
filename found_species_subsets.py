import os
import numpy as np
import re
import sys

# 所有传入的路径，脚本名后面的每个参数
paths = sys.argv[1:]
# 示例：打印一下接收到的所有路径
print("Received species list files:", paths)
print("开始寻找所有文件的公共物种并进行分组统计...")

# 如果想删除某些大类，把它们的名字写在这里；不想删除时设为 None 或 []
# 示例：删除 Mo_group 与 MoO_group
del_species = ['Mo_group', 'MoO_group','MoOS_group']  # or None, or []

# 统一为列表形式
if del_species is None:
    del_list = []
elif isinstance(del_species, str):
    del_list = [del_species]
else:
    del_list = del_species

# 第一部分：收集所有文件的物种集合（读取_initial文件）
all_species_sets = []
valid_dirs = []
for i, file_path in enumerate(paths):
    dir_path = os.path.dirname(file_path)
    list_initial = os.path.join(dir_path, 'species_list_initial.txt')
    mat_initial  = os.path.join(dir_path, 'species_time_matrix_initial.npy')

    if not os.path.exists(list_initial) or not os.path.exists(mat_initial):
        print(f"警告: 文件夹 {dir_path} 中缺少 species_list_initial.txt 或 species_time_matrix_initial.npy，跳过")
        continue

    with open(list_initial, 'r') as f:
        species_list = [line.strip() for line in f if line.strip()]
    all_species_sets.append(set(species_list))
    valid_dirs.append(dir_path)
    print(f"文件夹 {i+1}: {dir_path}，初始物种数: {len(species_list)}")

if not all_species_sets:
    raise RuntimeError("没有找到任何有效的初始物种列表文件")

# 求交集：公共物种
common_species = set.intersection(*all_species_sets)
common_species_list = sorted(common_species)
print(f"公共物种数量: {len(common_species_list)}")
print("公共物种:", common_species_list)

# 定义分组函数
def get_group(species_name):
    elems = set(re.findall(r'([A-Z][a-z]?)', species_name))
    key = elems.intersection({'Mo', 'O', 'S'})
    if   key == {'Mo'}:          return 'Mo_group'
    elif key == {'Mo','O'}:      return 'MoO_group'
    elif key == {'Mo','S'}:      return 'MoS_group'
    elif key == {'Mo','O','S'}:  return 'MoOS_group'
    else:                        return None

# 固定四个大类的顺序
all_groups = ['Mo_group', 'MoO_group', 'MoS_group', 'MoOS_group']

# 第二部分：处理每个文件夹——从_initial读取，处理后写入标准文件
for i, dir_path in enumerate(valid_dirs):
    print(f"\n处理文件夹 {i+1}/{len(valid_dirs)}: {dir_path}")
    list_initial = os.path.join(dir_path, 'species_list_initial.txt')
    mat_initial  = os.path.join(dir_path, 'species_time_matrix_initial.npy')
    list_out     = os.path.join(dir_path, 'species_list.txt')
    mat_out      = os.path.join(dir_path, 'species_time_matrix.npy')

    # 读取初始物种列表和矩阵
    with open(list_initial, 'r') as f:
        original_species = [line.strip() for line in f if line.strip()]
    original_matrix = np.load(mat_initial)
    n_frames = original_matrix.shape[1]

    # 保留公共物种
    common_idx = [original_species.index(sp) for sp in common_species_list]
    filtered = original_matrix[common_idx, :]

    # 初始化所有大类的汇总向量和成员列表
    group_sums    = {g: np.zeros(n_frames, dtype=int) for g in all_groups}
    group_members = {g: [] for g in all_groups}

    # 收集所有非公共物种，按组累加
    other_species = [sp for sp in original_species if sp not in common_species]
    for sp in other_species:
        grp = get_group(sp)
        if grp is None:
            print(f"  未识别分组: {sp}, 跳过")
        else:
            idx = original_species.index(sp)
            group_sums[grp]    += original_matrix[idx, :]
            group_members[grp].append(sp)

    # 打印每个大类包含的非公共物种
    print("  非公共物种分组统计:")
    for g in all_groups:
        members = group_members[g]
        print(f"    {g}: {len(members)} 个 -> {members}")

    # 确定最终要写入的组：从 all_groups 中去掉 del_list
    invalid = [g for g in del_list if g not in all_groups]
    if invalid:
        print(f"  警告：以下待删除类别非法，将被忽略：{invalid}")
    output_groups = [g for g in all_groups if g not in del_list]
    if del_list:
        print(f"  已删除类别: {[g for g in del_list if g in all_groups]}")

    # 构建新的矩阵：公共物种 + 剩余各组
    extras = [group_sums[g] for g in output_groups]
    new_mat = np.vstack([filtered] + extras)

    # 写入输出文件
    np.save(mat_out, new_mat)
    with open(list_out, 'w') as f:
        # 先写公共物种
        for sp in common_species_list:
            f.write(sp + '\n')
        # 再写保留的大类名称，保持顺序一致
        for g in output_groups:
            f.write(g + '\n')

    print(f"  更新完成: 保存到 {mat_out}, 新矩阵维度 {new_mat.shape}")

print("\n所有文件更新完成：species_time_matrix.npy 与 species_list.txt 已生成。")
