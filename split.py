import os
import pandas as pd
from tqdm import tqdm

# 配置路径
input_base_dir = r"D:\Python&Pytorch learning\pythonProject1\pythonProject1\results"
output_dir = r"D:\Python&Pytorch learning\my_model1\data\hcar1"
os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在

# 文件编号范围 (001 到 022)
start_idx = 1
end_idx = 22

# 创建文件级进度条
file_progress = tqdm(range(start_idx, end_idx + 1),
                     desc="处理文件中",
                     unit="文件",
                     colour='green',
                     bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')

for i in file_progress:
    # 生成文件名 (保持3位数字)
    file_num = str(i).zfill(3)

    # 输入文件路径
    input_dir = os.path.join(input_base_dir, f"split_{file_num}", "processed", f"split_{file_num}_cleaned")
    input_file = os.path.join(input_dir, f"split_{file_num}_cleaned_filtered.csv")

    # 输出文件路径
    output_file = os.path.join(output_dir, f"split_{file_num}_cleaned_filtered.csv")

    # 更新文件进度条描述
    file_progress.set_description(f"处理文件: split_{file_num}")

    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"\n警告: 文件不存在 - {input_file}")
        continue

    try:
        # 获取文件大小以创建块进度条
        file_size = os.path.getsize(input_file)
    except Exception as e:
        print(f"\n获取文件大小失败: {e}")
        continue

    # 分块读取大文件
    chunksize = 50000  # 根据内存调整块大小
    chunk_list = []

    # 初始化文件内ID计数器
    file_local_id = 1

    # 创建块级进度条
    with tqdm(total=file_size,
              desc=f"  处理块",
              unit='B',
              unit_scale=True,
              unit_divisor=1024,
              leave=False,  # 完成不保留进度条
              colour='blue') as chunk_progress:

        try:
            # 读取表头
            header = pd.read_csv(input_file, nrows=0).columns.tolist()

            # 初始化进度条（假设表头约1KB）
            chunk_progress.update(1024)

            # 分块读取数据
            for chunk in pd.read_csv(input_file, chunksize=chunksize):
                # 更新块进度条（估算处理数据量）
                processed_bytes = chunk.memory_usage(deep=True).sum()
                chunk_progress.update(processed_bytes / 1024)

                # 为当前块分配ID范围（格式：文件序列_文件内分子序列）
                chunk_size = len(chunk)

                # 生成符合格式的ID：文件序列(3位)_文件内分子序列(4位)
                chunk['mol_id'] = [
                    f"{file_num}_{str(id).zfill(4)}"
                    for id in range(file_local_id, file_local_id + chunk_size)
                ]

                file_local_id += chunk_size
                chunk_list.append(chunk)

        except Exception as e:
            print(f"\n处理文件时出错: {input_file}")
            print(f"错误详情: {e}")
            continue

    # 合并所有块并保存
    if chunk_list:
        result = pd.concat(chunk_list)
        result.to_csv(output_file, index=False)

        # 在文件进度条后添加统计信息
        file_progress.set_postfix_str(
            f"分子: {len(result):,}, 文件内ID: {file_num}_0001 到 {file_num}_{str(file_local_id - 1).zfill(4)}")
    else:
        print(f"\n文件无数据: {input_file}")

print("\n所有文件处理完成！")
print(f"总共处理了 {end_idx - start_idx + 1} 个文件")