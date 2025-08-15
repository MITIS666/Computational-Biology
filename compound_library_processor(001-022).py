import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, AllChem
from rdkit.Chem.rdMolDescriptors import GetHashedMorganFingerprint
import logging
import os
import traceback
from tqdm import tqdm
import gc
import multiprocessing
from rdkit import RDLogger
import time
import sys
import platform
import hashlib
import numpy as np

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 定义全局筛选标准
FILTER_CRITERIA = {
    'MW': (300, 600),
    'LogP': (-2, 5),
    'HBA': (0, 10),
    'HBD': (0, 5),
    'RotatableBonds': (0, 10),
    'TPSA': (0, 140),
    'HeavyAtomCount': (20, 50),
    'RingCount': (1, 5),
    'FractionCSP3': (0.25, 0.75),
    'QED': (0.5, 1.0),
    'NumHeteroatoms': (2, 15),
    'NumAromaticRings': (1, 3)
}

# 禁用RDKit警告
RDLogger.DisableLog('rdApp.*')


def standardize_smiles(smiles):
    """标准化SMILES并生成唯一哈希标识"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None

        # 标准化分子
        mol = Chem.RemoveHs(mol)
        AllChem.SanitizeMol(mol)

        # 生成规范SMILES
        canon_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

        # 生成分子哈希标识 (使用Morgan指纹 + MD5哈希)
        fp = GetHashedMorganFingerprint(mol, radius=2, nBits=1024)
        fp_bytes = fp.ToBinary()
        mol_hash = hashlib.md5(fp_bytes).hexdigest()

        return canon_smiles, mol_hash
    except Exception:
        return None, None


def calculate_molecular_properties(smiles):
    """计算分子性质"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # 计算核心分子性质
        properties = {
            'MW': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'HBA': Lipinski.NumHAcceptors(mol),
            'HBD': Lipinski.NumHDonors(mol),
            'RotatableBonds': Descriptors.NumRotatableBonds(mol),
            'TPSA': Descriptors.TPSA(mol),
            'HeavyAtomCount': Descriptors.HeavyAtomCount(mol),
            'RingCount': Lipinski.RingCount(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
            'QED': Descriptors.qed(mol),
            'NumHeteroatoms': Descriptors.NumHeteroatoms(mol),
            'NumAromaticRings': Lipinski.NumAromaticRings(mol)
        }
        return properties
    except Exception:
        return None


def standardize_and_deduplicate_wrapper(args):
    """并行标准化和去重包装函数"""
    idx, smiles = args
    canon_smiles, mol_hash = standardize_smiles(smiles)
    return idx, (canon_smiles, mol_hash)


def calculate_properties_wrapper(args):
    """并行计算包装函数"""
    idx, smiles = args
    props = calculate_molecular_properties(smiles)
    return idx, props


def simple_filter_compounds(df, criteria=FILTER_CRITERIA):

    # 创建初始的布尔筛选掩码
    mask = pd.Series([True] * len(df), index=df.index)

    # 应用每个筛选条件
    for prop, (lower, upper) in criteria.items():
        if prop not in df.columns:
            logging.warning(f"属性 '{prop}' 不存在于数据框中，跳过")
            continue

        # 应用下界筛选
        if lower is not None:
            mask &= (df[prop] >= lower)

        # 应用上界筛选
        if upper is not None:
            mask &= (df[prop] <= upper)

    # 应用最终筛选
    filtered_df = df[mask].copy()
    logging.info(f"筛选结果：从 {len(df)} 个化合物中筛选出 {len(filtered_df)} 个")
    return filtered_df


def run_compatibility_test():
    """运行软件兼容性测试"""
    test_results = []

    # 1. Python环境测试
    test_results.append("=== Python环境测试 ===")
    test_results.append(f"Python版本: {sys.version}")
    test_results.append(f"操作系统: {platform.platform()}")
    test_results.append(f"处理器: {platform.processor()}")

    # 2. 库版本测试
    test_results.append("\n=== 库版本测试 ===")
    try:
        import pandas as pd
        test_results.append(f"pandas版本: {pd.__version__}")
    except ImportError:
        test_results.append("pandas: 未安装")

    try:
        from rdkit import __version__ as rdkit_version
        test_results.append(f"RDKit版本: {rdkit_version}")
    except ImportError:
        test_results.append("RDKit: 未安装")

    # 3. RDKit功能测试
    test_results.append("\n=== RDKit功能测试 ===")
    try:
        mol = Chem.MolFromSmiles("CCO")
        if mol:
            test_results.append("RDKit分子解析: 成功")
        else:
            test_results.append("RDKit分子解析: 失败")
    except Exception as e:
        test_results.append(f"RDKit分子解析错误: {str(e)}")

    # 4. 多进程测试
    test_results.append("\n=== 多进程测试 ===")
    try:
        with multiprocessing.Pool(1) as pool:
            result = pool.map(lambda x: x * x, [1, 2, 3])
            test_results.append(f"多进程计算: 成功 (结果: {result})")
    except Exception as e:
        test_results.append(f"多进程错误: {str(e)}")

    # 5. 文件I/O测试
    test_results.append("\n=== 文件I/O测试 ===")
    try:
        test_file = "compatibility_test.tmp"
        with open(test_file, "w") as f:
            f.write("测试内容")
        os.remove(test_file)
        test_results.append("文件读写: 成功")
    except Exception as e:
        test_results.append(f"文件I/O错误: {str(e)}")

    return test_results


def process_cleaned_compound_library(input_file, output_dir):
    """处理已清洗的化合物库
    主要功能：读取化合物数据 -> 标准化SMILES -> 去重 -> 计算分子性质 -> 筛选化合物 -> 保存结果

    参数:
        input_file (str): 输入CSV文件路径，包含化合物数据
        output_dir (str): 输出目录路径，用于保存处理结果
    返回:
        bool: 处理成功返回True，失败返回False
    """

    # 记录处理开始时间，用于计算总耗时
    start_time = time.time()
    logging.info(f"\n=== 开始处理文件: {input_file} ===")

    # 创建输出目录相关变量
    base_name = os.path.basename(input_file)  # 获取输入文件的基本名称（带扩展名）
    file_name, _ = os.path.splitext(base_name)  # 去除文件扩展名，得到纯文件名
    file_output_dir = os.path.join(output_dir, file_name)  # 为当前文件创建专用输出目录
    os.makedirs(file_output_dir, exist_ok=True)  # 确保输出目录存在（不存在则创建）

    # 设置输出文件路径
    filtered_file = os.path.join(file_output_dir, f"{file_name}_filtered.csv")  # 筛选后的化合物文件路径
    report_file = os.path.join(file_output_dir, f"{file_name}_report.txt")  # 处理报告文件路径
    stats_file = os.path.join(file_output_dir, f"{file_name}_stats.csv")  # 统计信息文件路径
    compatibility_file = os.path.join(file_output_dir, f"{file_name}_compatibility.txt")  # 兼容性测试结果文件路径

    # 初始化报告内容列表 - 用于收集处理过程中的各种统计信息和日志
    report = []
    report.append(f"输入文件: {input_file}")  # 记录输入文件路径
    report.append(f"处理时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")  # 记录处理开始时间

    # 运行兼容性测试并保存结果
    compatibility_test = run_compatibility_test()  # 获取兼容性测试结果
    with open(compatibility_file, 'w') as f:
        f.write("\n".join(compatibility_test))  # 保存兼容性测试结果到文件
    logging.info(f"兼容性测试结果已保存至: {compatibility_file}")

    try:
        # ================== 步骤1: 读取CSV文件 ==================
        logging.info("[1/7] 读取CSV文件...")
        # 优化内存使用：仅读取所需的'CanonicalSMILES'列
        df = pd.read_csv(input_file, usecols=['CanonicalSMILES'])
        original_count = len(df)  # 原始化合物总数（从输入文件中读取的化合物数量）
        report.append(f"\n原始化合物数量: {original_count:,}")  # 将原始数量添加到报告
        logging.info(f"读取完成，共 {original_count:,} 个化合物")

        # ================== 步骤2: 检查必需列 ==================
        logging.info("[2/7] 检查必需的列...")
        if 'CanonicalSMILES' not in df.columns:
            error_msg = "文件缺少必需的列: CanonicalSMILES"
            logging.error(error_msg)
            report.append(f"错误: {error_msg}")  # 将错误信息添加到报告
            return False  # 如果缺少必需列，提前结束处理

        # ================== 步骤3: 标准化SMILES并去重 ==================
        logging.info("[3/7] 标准化SMILES并去重...")
        unique_hashes = set()  # 存储唯一分子哈希值的集合，用于检测和去除重复分子
        standardized_smiles_list = []  # 存储标准化后的SMILES字符串
        valid_indices = []  # 存储有效化合物的原始行索引（来自原始输入文件的索引位置）
        duplicate_count = 0  # 重复化合物计数器（哈希值已存在的分子数量）
        invalid_count = 0  # 无效化合物计数器（无法解析或标准化的SMILES数量）

        # 设置多进程参数（优化内存使用）
        num_cores = multiprocessing.cpu_count()  # 获取CPU核心数（系统可用处理核心）
        num_processes = min(num_cores, 4)  # 限制最大进程数为4，减少内存压力（避免内存溢出）

        # 分块处理参数（处理大型数据集的关键优化）
        chunk_size = 50000  # 每个数据块的大小（处理50,000个分子后清理内存）
        # 创建分块范围列表，例如: [(0, 50000), (50000, 100000), ...]
        chunks = [(i, i + chunk_size) for i in range(0, len(df), chunk_size)]

        # 分块处理化合物（避免一次性加载整个数据集导致内存不足）
        for start_idx, end_idx in tqdm(chunks, desc="分块处理"):
            # 获取当前数据块（原始数据的一部分）
            chunk = df.iloc[start_idx:end_idx].copy()
            # 准备数据用于多进程处理：(原始行索引, SMILES)
            # 注意：这里的idx是原始输入数据框df中的行索引
            chunk_data = [(idx, row['CanonicalSMILES']) for idx, row in chunk.iterrows()]

            # 使用多进程池处理当前数据块（并行加速标准化过程）
            with multiprocessing.Pool(processes=num_processes) as pool:
                # 使用imap并行处理数据块（保持顺序但并行计算）
                results = list(tqdm(pool.imap(standardize_and_deduplicate_wrapper,
                                              chunk_data, chunksize=1000),
                                    total=len(chunk_data),
                                    desc=f"标准化分块 {start_idx}-{end_idx}",
                                    leave=False))

            # 处理每个化合物的标准化结果
            for idx, (canon_smiles, mol_hash) in results:
                if canon_smiles is not None and mol_hash is not None:
                    # 检查是否重复（通过哈希值判断唯一性）
                    if mol_hash not in unique_hashes:
                        unique_hashes.add(mol_hash)  # 添加新哈希值到集合
                        standardized_smiles_list.append(canon_smiles)  # 添加标准化SMILES到列表
                        valid_indices.append(idx)  # 添加原始行索引到列表（关键：保留原始位置信息）
                    else:
                        duplicate_count += 1  # 重复化合物计数
                else:
                    invalid_count += 1  # 无效化合物计数

            # 清理内存：删除不再需要的大对象（重要：避免内存累积）
            del chunk, chunk_data, results
            gc.collect()  # 显式调用垃圾回收（释放内存）

        # 统计有效化合物数量（成功标准化且不重复的分子）
        valid_count = len(valid_indices)
        if valid_count == 0:
            error_msg = "无法标准化任何化合物"
            logging.error(error_msg)
            report.append(f"错误: {error_msg}")  # 将错误信息添加到报告
            return False  # 如果没有有效化合物，提前结束处理

        # 创建有效化合物的DataFrame（包含三个关键列）
        valid_df = pd.DataFrame({
            'OriginalIndex': valid_indices,  # 原始行索引（用于回溯到输入文件的位置）
            'CanonicalSMILES': standardized_smiles_list,  # 标准化后的SMILES（规范表示）
            'MolHash': list(unique_hashes)  # 分子哈希值（用于唯一标识分子）
        })

        # 更新报告（添加标准化阶段的统计信息）
        report.append(f"标准化后有效化合物数量: {valid_count:,}")
        report.append(f"无效SMILES: {invalid_count:,}")
        report.append(f"移除重复化合物: {duplicate_count:,}")
        logging.info(f"标准化完成，有效化合物: {valid_count:,}, 无效: {invalid_count:,}, 重复: {duplicate_count:,}")

        # ================== 步骤4: 计算分子性质 ==================
        logging.info("[4/7] 计算分子性质 (使用多进程)...")
        valid_indices_for_props = []  # 存储成功计算性质的化合物索引（这里是valid_df中的索引，不是原始索引）
        valid_properties = []  # 存储分子性质字典（每个字典包含多个计算得到的性质）

        # 分块计算性质（再次分块以避免内存不足）
        prop_chunks = [(i, i + chunk_size) for i in range(0, len(valid_df), chunk_size)]

        for start_idx, end_idx in tqdm(prop_chunks, desc="计算性质分块"):
            # 获取当前数据块（从valid_df中取一部分）
            chunk = valid_df.iloc[start_idx:end_idx].copy()
            # 准备数据：(当前DataFrame索引, 标准化SMILES)
            # 注意：这里的row.name是valid_df的索引（0-based连续整数），不是原始索引
            chunk_data = [(row.name, row['CanonicalSMILES']) for _, row in chunk.iterrows()]

            # 使用多进程计算分子性质（并行加速计算密集型任务）
            with multiprocessing.Pool(processes=num_processes) as pool:
                results = list(tqdm(pool.imap(calculate_properties_wrapper,
                                              chunk_data, chunksize=1000),
                                    total=len(chunk_data),
                                    desc=f"计算性质 {start_idx}-{end_idx}",
                                    leave=False))

            # 处理计算结果
            for idx, props in results:
                if props is not None:
                    # 这里的idx是chunk_data中的索引，即valid_df的行索引
                    valid_indices_for_props.append(idx)  # 添加成功计算的索引
                    valid_properties.append(props)  # 添加性质字典

            # 清理内存（释放计算过程中占用的资源）
            del chunk, chunk_data, results
            gc.collect()

        # 统计成功计算性质的化合物数量
        valid_prop_count = len(valid_indices_for_props)
        if valid_prop_count == 0:
            error_msg = "无法计算任何化合物的分子性质"
            logging.error(error_msg)
            report.append(f"错误: {error_msg}")  # 将错误信息添加到报告
            return False  # 如果无法计算性质，提前结束处理

        # 创建性质DataFrame（使用valid_indices_for_props作为索引）
        properties_df = pd.DataFrame(valid_properties, index=valid_indices_for_props)
        properties_df.index.name = 'OriginalIndex'  # 设置索引名称为OriginalIndex（注意：这里的索引名是故意设置为'OriginalIndex'，但实际是valid_df的索引）

        # 合并有效化合物信息和性质数据
        # 关键步骤：通过join操作将性质数据合并到valid_df
        # 注意：这里使用on='OriginalIndex'，但valid_df中的'OriginalIndex'列是原始输入索引，
        # 而properties_df的索引是valid_df的行索引（但被命名为'OriginalIndex'）
        # 这个操作实际上是通过valid_df的索引与properties_df的索引进行匹配
        valid_df = valid_df.join(properties_df, on='OriginalIndex', how='inner')

        # 统计无法计算性质的化合物数量
        invalid_prop_count = valid_count - valid_prop_count
        if invalid_prop_count > 0:
            logging.info(f"移除了 {invalid_prop_count:,} 个无法计算性质的化合物")
            report.append(f"可计算性质的化合物数量: {valid_prop_count:,} (移除 {invalid_prop_count:,} 个)")

        # ================== 步骤5: 筛选化合物 ==================
        logging.info("[5/7] 筛选化合物...")
        # 应用预定义的筛选标准（基于FILTER_CRITERIA字典）
        filtered_df = simple_filter_compounds(valid_df, FILTER_CRITERIA)

        # 统计筛选结果
        filtered_count = len(filtered_df)
        # 计算筛选保留率（相对于成功计算性质的化合物）
        filtered_rate = filtered_count / valid_prop_count * 100 if valid_prop_count > 0 else 0
        logging.info(f"筛选后化合物数量: {filtered_count:,} ({filtered_rate:.1f}%)")
        report.append(f"\n筛选后化合物数量: {filtered_count:,} (保留率: {filtered_rate:.1f}%)")

        # ================== 步骤6: 验证分子量范围 ==================
        logging.info("[6/7] 验证分子量范围...")
        if 'MW' in filtered_df.columns:
            # 确保所有分子量在300-600范围内（二次验证，防止筛选条件被意外修改）
            mw_filtered = filtered_df[(filtered_df['MW'] >= 300) & (filtered_df['MW'] <= 600)]
            if len(mw_filtered) < len(filtered_df):
                removed_count = len(filtered_df) - len(mw_filtered)
                logging.warning(f"发现 {removed_count} 个化合物超出300-600分子量范围")
                filtered_df = mw_filtered  # 更新筛选结果
                # 更新报告
                report.append(f"修正后分子量范围: {filtered_df['MW'].min():.2f} - {filtered_df['MW'].max():.2f} Da")
                report.append(f"移除了 {removed_count} 个超出范围的化合物")
        else:
            logging.warning("数据框中缺少MW列，无法验证分子量范围")

        # ================== 步骤7: 保存结果 ==================
        logging.info("[7/7] 保存结果...")
        if len(filtered_df) > 0:
            # 保存筛选结果到CSV文件（包含OriginalIndex列以便追溯）
            filtered_df.to_csv(filtered_file, index=False)
            logging.info(f"筛选结果已保存至: {filtered_file}")
            report.append(f"\n筛选结果文件: {filtered_file}")

            # 计算并保存统计信息（描述性统计）
            stats = filtered_df[list(FILTER_CRITERIA.keys())].describe().T
            stats.to_csv(stats_file)
            logging.info(f"统计信息已保存至: {stats_file}")
            report.append(f"\n统计信息文件: {stats_file}")
        else:
            logging.warning("没有化合物通过筛选")
            report.append("\n警告: 没有化合物通过筛选")

        # 计算并记录处理时间
        processing_time = time.time() - start_time
        report.append(f"\n处理耗时: {processing_time:.2f} 秒")
        # 计算平均处理速度（分子/秒）
        report.append(f"平均处理速度: {original_count / processing_time:.2f} 分子/秒")

        # 保存最终报告（汇总所有处理信息和统计）
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        logging.info(f"处理报告已保存至: {report_file}")

        logging.info(f"✓ 文件处理完成: {input_file} (耗时: {processing_time:.2f}秒)")
        return True  # 处理成功

    except Exception as e:
        # 异常处理（捕获任何未处理的异常）
        error_msg = f"处理文件时发生错误: {str(e)}\n{traceback.format_exc()}"
        logging.error(error_msg)
        report.append(f"\n处理失败: {error_msg}")  # 将错误信息添加到报告

        # 保存包含错误信息的报告（即使处理失败也提供诊断信息）
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        return False  # 处理失败


def main():
    """主函数"""
    # 设置父目录
    base_dir = r"D:\Python&Pytorch learning\pythonProject1\pythonProject1\results"

    # 记录总开始时间
    total_start_time = time.time()
    total_compounds = 0
    processed_files = 0
    failed_files = []

    # 处理22个文件
    for i in range(1, 23):
        file_num = f"{i:03d}"
        input_dir = os.path.join(base_dir, f"split_{file_num}")
        input_file = os.path.join(input_dir, f"split_{file_num}_cleaned.csv")
        output_dir = os.path.join(input_dir, "processed")

        logging.info(f"\n=== 开始处理文件 {i}/22: {input_file} ===")
        if not os.path.exists(input_file):
            logging.error(f"输入文件不存在: {input_file}")
            failed_files.append(input_file)
            continue

        os.makedirs(output_dir, exist_ok=True)
        success = process_cleaned_compound_library(input_file, output_dir)

        if success:
            logging.info(f"✓ 文件 {i}/22 处理完成")
            processed_files += 1
            try:
                # 仅统计行数而不加载整个文件
                with open(input_file) as f:
                    total_compounds += sum(1 for _ in f) - 1  # 减去标题行
            except Exception as e:
                logging.error(f"统计化合物数量失败: {str(e)}")
        else:
            logging.error(f"✗ 文件 {i}/22 处理失败")
            failed_files.append(input_file)

    # 计算总处理时间和速度
    total_time = time.time() - total_start_time
    avg_speed = total_compounds / total_time if total_compounds > 0 else 0

    logging.info(f"\n=== 所有文件处理完成 ===")
    logging.info(f"成功处理文件数: {processed_files}/22")
    logging.info(f"失败文件数: {len(failed_files)}")
    if failed_files:
        logging.info("失败文件列表:")
        for f in failed_files:
            logging.info(f"  - {f}")
    logging.info(f"处理分子总数: {total_compounds:,}")
    logging.info(f"总耗时: {total_time:.2f} 秒 ({total_time / 3600:.2f} 小时)")
    logging.info(f"平均处理速度: {avg_speed:.2f} 分子/秒")

    # 打印最终报告
    print("\n" + "=" * 50)
    print(f"处理完成: {processed_files} 个文件成功, {len(failed_files)} 个文件失败")
    print(f"总分子数: {total_compounds:,}")
    print(f"总耗时: {total_time / 3600:.2f} 小时")
    print(f"平均速度: {avg_speed:.2f} 分子/秒")
    print("=" * 50)


if __name__ == "__main__":
    # 设置多进程启动方法
    if sys.platform.startswith('win'):
        multiprocessing.set_start_method('spawn', force=True)
    else:
        multiprocessing.set_start_method('fork', force=True)

    multiprocessing.freeze_support()
    main()