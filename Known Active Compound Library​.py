import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, DataStructs
from rdkit.Chem.MolStandardize import rdMolStandardize
import hashlib
from tqdm import tqdm
import os
import glob
import chardet
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def detect_file_encoding(file_path):
    """检测文件编码"""
    with open(file_path, 'rb') as f:
        result = chardet.detect(f.read(100000))
    return result['encoding']


def read_compound_library(file_path):
    """读取化合物库CSV文件"""
    try:
        encoding = detect_file_encoding(file_path)
        logging.info(f"检测到文件编码: {encoding}")
        df = pd.read_csv(file_path, encoding=encoding)
        logging.info(f"成功读取 {len(df)} 个化合物（使用{encoding}编码）")
        logging.info(f"CSV列名: {list(df.columns)}")
        return df
    except UnicodeDecodeError:
        logging.warning(f"UnicodeDecodeError: {encoding}编码读取失败，尝试GBK编码 - {file_path}")
        try:
            df = pd.read_csv(file_path, encoding='gbk')
            logging.info(f"成功读取 {len(df)} 个化合物（使用GBK编码）")
            return df
        except:
            logging.warning(f"GBK编码也失败，尝试忽略错误字符 - {file_path}")
            try:
                df = pd.read_csv(file_path, encoding='gbk', errors='ignore')
                logging.info(f"成功读取 {len(df)} 个化合物（忽略错误字符）")
                return df
            except Exception as e:
                logging.error(f"读取文件时发生异常 - {file_path}: {e}")
                return None
    except Exception as e:
        logging.error(f"读取文件时发生异常 - {file_path}: {e}")
        return None


def standardize_molecule(smiles):
    """标准化分子结构"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None

        # 去除盐和片段
        largest_fragment = rdMolStandardize.LargestFragmentChooser().choose(mol)

        # 中和电荷
        uncharger = rdMolStandardize.Uncharger()
        standardized_mol = uncharger.uncharge(largest_fragment)

        # 生成规范SMILES
        canonical_smiles = Chem.MolToSmiles(standardized_mol, isomericSmiles=False, canonical=True)

        # 计算哈希值
        hash_value = hashlib.md5(canonical_smiles.encode('utf-8')).hexdigest()

        return canonical_smiles, hash_value
    except Exception as e:
        logging.warning(f"标准化时出错 - {smiles}: {str(e)}")
        return None, None


def calculate_molecular_properties(mol):
    """计算分子性质"""
    try:
        if mol is None:
            return None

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
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'NumAliphaticRings': Lipinski.NumAliphaticRings(mol),
            'NumSaturatedRings': Lipinski.NumSaturatedRings(mol),
            'NumHeterocycles': Lipinski.NumHeterocycles(mol),
            'NumAromaticHeterocycles': Lipinski.NumAromaticHeterocycles(mol),
            'NumSaturatedHeterocycles': Lipinski.NumSaturatedHeterocycles(mol),
            'NumAmideBonds': Lipinski.NumAmideBonds(mol)
        }
        return properties
    except Exception as e:
        logging.warning(f"计算分子性质时出错: {str(e)}")
        return None


def filter_compounds(df, criteria=None):
    """筛选化合物"""
    if criteria is None:
        criteria = {
            'MW': (300, 600),
            'LogP': (-2, 5),
            'QED': (0.4, 1.0),
            'NumAromaticRings': (1, None),
            'NumHeteroatoms': (2, None),
            'HBA': (2, 10),
            'HBD': (0, 5)
        }

    # 确保所有需要的列都存在
    missing_columns = [col for col in criteria.keys() if col not in df.columns]
    if missing_columns:
        logging.error(f"数据中缺少必要的列: {missing_columns}")
        return None, None, None

    filtered_indices = []
    fail_reasons = {prop: 0 for prop in criteria.keys()}
    fail_reasons['other'] = 0

    for idx, row in df.iterrows():
        pass_filter = True
        for prop, (lower, upper) in criteria.items():
            value = row[prop]
            if pd.isna(value):
                pass_filter = False
                fail_reasons['other'] += 1
                break

            if lower is not None and value < lower:
                pass_filter = False
                fail_reasons[prop] += 1
                break

            if upper is not None and value > upper:
                pass_filter = False
                fail_reasons[prop] += 1
                break

        if pass_filter:
            filtered_indices.append(idx)
        else:
            fail_reasons['other'] += 1

    # 记录筛选结果
    logging.info(f"筛选统计:")
    for prop, count in fail_reasons.items():
        if prop != 'other':
            lower, upper = criteria[prop]
            range_str = f"{lower if lower is not None else '-∞'} to {upper if upper is not None else '+∞'}"
            logging.info(f"  - {prop} ({range_str}): {count} 个化合物被过滤")

    filtered_df = df.iloc[filtered_indices].copy()
    filtered_count = len(filtered_df)
    original_count = len(df)
    filtered_rate = filtered_count / original_count * 100 if original_count > 0 else 0

    logging.info(f"筛选结果：从 {original_count} 个化合物中筛选出 {filtered_count} 个 ({filtered_rate:.1f}%)")
    return filtered_df, fail_reasons


def remove_duplicates(df, hash_column='Hash'):
    """基于哈希值去重"""
    unique_df = df.drop_duplicates(subset=[hash_column])
    logging.info(f"去重结果：从 {len(df)} 个化合物中保留 {len(unique_df)} 个唯一结构")
    return unique_df


def structural_diversity_analysis(molecules):
    """结构多样性分析（无可视化）"""
    try:
        if len(molecules) < 2:
            logging.warning("分子数量不足，无法进行多样性分析")
            return None

        # 计算Tanimoto相似度矩阵
        fps = [Chem.RDKFingerprint(mol) for mol in molecules]
        n = len(fps)
        similarity_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim

        # 计算多样性指标
        upper_tri = similarity_matrix[np.triu_indices(n, k=1)]
        avg_similarity = np.mean(upper_tri)
        min_similarity = np.min(upper_tri)
        max_similarity = np.max(upper_tri)

        logging.info(f"结构多样性分析:")
        logging.info(f"  - 平均相似度: {avg_similarity:.3f}")
        logging.info(f"  - 最小相似度: {min_similarity:.3f}")
        logging.info(f"  - 最大相似度: {max_similarity:.3f}")

        return {
            'avg_similarity': avg_similarity,
            'min_similarity': min_similarity,
            'max_similarity': max_similarity
        }

    except Exception as e:
        logging.error(f"结构多样性分析时出错: {str(e)}")
        return None


def process_compound_library(input_file, output_dir, smiles_column='SMILES'):
    """处理化合物库"""
    logging.info(f"\n=== 开始处理文件: {input_file} ===")

    # 创建输出目录
    base_name = os.path.basename(input_file)
    file_name, ext = os.path.splitext(base_name)
    file_output_dir = os.path.join(output_dir, file_name)
    os.makedirs(file_output_dir, exist_ok=True)

    # 设置输出文件路径
    cleaned_file = os.path.join(file_output_dir, f"{file_name}_cleaned.csv")
    filtered_file = os.path.join(file_output_dir, f"{file_name}_filtered.csv")
    report_file = os.path.join(file_output_dir, f"{file_name}_report.txt")

    # 初始化报告
    report = []

    # 1. 读取数据
    logging.info("[1/8] 读取CSV文件...")
    df = read_compound_library(input_file)
    if df is None or df.empty:
        logging.error("文件读取失败或为空，跳过处理")
        return

    original_count = len(df)
    report.append(f"原始化合物数量: {original_count}")

    # 2. 检查SMILES列
    logging.info("[2/8] 检查SMILES列...")
    if smiles_column not in df.columns:
        logging.error(f"CSV中未找到 '{smiles_column}' 列")
        return

    # 3. 标准化分子
    logging.info("[3/8] 标准化分子结构...")
    standardized_data = []
    invalid_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="标准化处理"):
        smiles = row[smiles_column]
        if pd.isna(smiles) or not isinstance(smiles, str):
            invalid_indices.append(idx)
            continue

        canonical_smiles, hash_value = standardize_molecule(smiles)
        if canonical_smiles and hash_value:
            standardized_data.append({
                'OriginalSMILES': smiles,
                'CanonicalSMILES': canonical_smiles,
                'Hash': hash_value
            })
        else:
            invalid_indices.append(idx)

    # 移除无效化合物
    if invalid_indices:
        df = df.drop(invalid_indices)
        success_count = len(df)
        failure_count = len(invalid_indices)
        success_rate = success_count / original_count * 100
        logging.info(
            f"移除了 {failure_count} 个无效化合物 ({original_count} → {success_count}, 成功率: {success_rate:.1f}%)")
        report.append(f"标准化后有效化合物数量: {success_count} (移除 {failure_count} 个无效化合物)")
    else:
        logging.info("所有化合物均有效")
        report.append("所有化合物均有效")

    # 添加标准化数据
    standard_df = pd.DataFrame(standardized_data)
    df = pd.concat([df.reset_index(drop=True), standard_df], axis=1)

    # 4. 去重
    logging.info("[4/8] 基于结构去重...")
    unique_df = remove_duplicates(df)
    unique_count = len(unique_df)
    duplicate_count = len(df) - unique_count
    report.append(f"去重后唯一化合物数量: {unique_count} (移除 {duplicate_count} 个重复化合物)")

    # 5. 计算分子性质
    logging.info("[5/8] 计算分子性质...")
    properties_list = []
    valid_mols = []

    for idx, row in tqdm(unique_df.iterrows(), total=len(unique_df), desc="计算性质"):
        smiles = row['CanonicalSMILES']
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            props = calculate_molecular_properties(mol)
            if props:
                properties_list.append(props)
                valid_mols.append(mol)
            else:
                properties_list.append(None)
        else:
            properties_list.append(None)

    # 添加性质数据
    properties_df = pd.DataFrame(properties_list)
    properties_df.index = unique_df.index
    unique_df = pd.concat([unique_df, properties_df], axis=1)

    # 保存清洗后的数据
    unique_df.to_csv(cleaned_file, index=False)
    logging.info(f"清洗后的化合物库已保存至: {cleaned_file}")

    # 6. 筛选化合物
    logging.info("[6/8] 筛选化合物...")
    filtered_df, filtered_properties, fail_reasons = filter_compounds(
        unique_df,
        properties_df,
        criteria={
            'MW': (300, 600),
            'LogP': (-2, 5),
            'QED': (0.4, 1.0),
            'NumAromaticRings': (1, None),
            'NumHeteroatoms': (2, None),
            'HBA': (2, 10),
            'HBD': (0, 5)
        }
    )

    filtered_count = len(filtered_df)
    filtered_rate = filtered_count / len(unique_df) * 100
    logging.info(f"筛选后化合物数量: {filtered_count} ({filtered_rate:.1f}%)")
    report.append(f"筛选后化合物数量: {filtered_count} (保留率: {filtered_rate:.1f}%)")

    # 添加筛选原因到报告
    report.append("\n筛选统计:")
    for prop, count in fail_reasons.items():
        if prop != 'other':
            report.append(f"  - {prop}: {count} 个化合物被过滤")

    # 7. 保存筛选结果
    logging.info("[7/8] 保存筛选结果...")
    result_df = pd.concat([filtered_df.reset_index(drop=True), filtered_properties.reset_index(drop=True)], axis=1)
    result_df.to_csv(filtered_file, index=False)
    logging.info(f"筛选结果已保存至: {filtered_file}")

    # 8. 结构多样性分析
    logging.info("[8/8] 结构多样性分析...")
    if filtered_count > 1:
        diversity_metrics = structural_diversity_analysis(valid_mols[:1000])
        if diversity_metrics:
            report.append("\n结构多样性分析:")
            report.append(f"  - 平均相似度: {diversity_metrics['avg_similarity']:.3f}")
            report.append(f"  - 最小相似度: {diversity_metrics['min_similarity']:.3f}")
            report.append(f"  - 最大相似度: {diversity_metrics['max_similarity']:.3f}")

    # 保存报告
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    logging.info(f"处理报告已保存至: {report_file}")

    logging.info(f"✓ 文件处理完成: {input_file}")


def main():
    # 设置文件路径
    input_file = "D:/Python&Pytorch learning/pythonProject1/pythonProject1/results/已知活性化合物库(Known Active Compound Library​)/已知活性化合物库(Known Active Compound Library​)_cleaned.csv"
    output_file = os.path.join(os.path.dirname(input_file),
                               "已知活性化合物库(Known Active Compound Library​)_filtered.csv")
    report_file = os.path.join(os.path.dirname(input_file), "筛选报告.txt")

    logging.info(f"开始处理文件: {input_file}")

    # 1. 读取数据
    try:
        df = pd.read_csv(input_file, encoding='utf-8')
        logging.info(f"成功读取 {len(df)} 个化合物")
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(input_file, encoding='gbk')
            logging.info(f"成功读取 {len(df)} 个化合物 (使用GBK编码)")
        except Exception as e:
            logging.error(f"读取文件失败: {str(e)}")
            return

    # 2. 筛选化合物
    filtered_df, fail_reasons = filter_compounds(df)

    if filtered_df is None:
        return

    # 3. 保存筛选结果
    filtered_df.to_csv(output_file, index=False, encoding='utf-8')
    logging.info(f"筛选结果已保存至: {output_file}")

    # 4. 生成报告
    report_lines = [
        "化合物库筛选报告",
        "=" * 40,
        f"输入文件: {os.path.basename(input_file)}",
        f"原始化合物数量: {len(df)}",
        f"筛选后化合物数量: {len(filtered_df)}",
        f"保留率: {len(filtered_df) / len(df) * 100:.1f}%",
        "\n筛选标准:",
        "  - 分子量 (MW): 300 - 600",
        "  - LogP: -2 - 5",
        "  - QED: 0.4 - 1.0",
        "  - 芳香环数量 (NumAromaticRings): ≥1",
        "  - 杂原子数量 (NumHeteroatoms): ≥2",
        "  - 氢键受体 (HBA): 2 - 10",
        "  - 氢键供体 (HBD): 0 - 5",
        "\n筛选统计:"
    ]

    for prop, count in fail_reasons.items():
        if prop != 'other':
            report_lines.append(f"  - {prop}: {count} 个化合物被过滤")

    report_lines.append(f"  - 其他原因: {fail_reasons['other']} 个化合物被过滤")

    # 添加分子性质统计
    if not filtered_df.empty:
        report_lines.extend([
            "\n筛选后化合物的性质统计:",
            f"  - 平均分子量: {filtered_df['MW'].mean():.2f}",
            f"  - 平均LogP: {filtered_df['LogP'].mean():.2f}",
            f"  - 平均QED: {filtered_df['QED'].mean():.3f}",
            f"  - 芳香环数量范围: {filtered_df['NumAromaticRings'].min()} - {filtered_df['NumAromaticRings'].max()}",
            f"  - 杂原子数量范围: {filtered_df['NumHeteroatoms'].min()} - {filtered_df['NumHeteroatoms'].max()}",
            f"  - 氢键受体数量范围: {filtered_df['HBA'].min()} - {filtered_df['HBA'].max()}",
            f"  - 氢键供体数量范围: {filtered_df['HBD'].min()} - {filtered_df['HBD'].max()}"
        ])

    # 保存报告
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    logging.info(f"筛选报告已保存至: {report_file}")
    logging.info("筛选完成!")

if __name__ == "__main__":
    main()