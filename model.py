import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
import glob
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, MolSurf, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.preprocessing import StandardScaler, RobustScaler
from torch.utils.data import Dataset, random_split
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.loader import DataLoader
import logging
import traceback
import time
import multiprocessing

# 配置日志
logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')


# 权重初始化函数
def init_weights(module):
    """初始化模型权重"""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)
    elif isinstance(module, GCNConv):
        nn.init.xavier_uniform_(module.lin.weight)
        if module.lin.bias is not None:
            nn.init.constant_(module.lin.bias, 0)


class EnhancedGNN(nn.Module):
    """增强型图神经网络模型 - 集成全局特征和1D卷积"""

    def __init__(self, node_dim, global_feature_dim, hidden_dim=256, dropout=0.3):
        super(EnhancedGNN, self).__init__()
        self.global_feature_dim = global_feature_dim

        # 图卷积层
        self.conv1 = GCNConv(node_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)

        # 1D卷积层
        self.conv1d = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        # 全局特征处理层
        self.global_feature_proj = nn.Sequential(
            nn.Linear(global_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout))

        # IC50预测头
        self.ic50_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 4),
            nn.BatchNorm1d(hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim * 4, hidden_dim * 4, dropout),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim * 2, hidden_dim * 2, dropout),
            nn.Linear(hidden_dim * 2, 1)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        global_features = data.global_features

        # 确保全局特征是二维的 [batch_size, feature_dim]
        if global_features.dim() == 1:
            batch_size = global_features.size(0) // self.global_feature_dim
            global_features = global_features.view(batch_size, self.global_feature_dim)

        # 图卷积处理
        x = self.conv1(x, edge_index)
        x = F.gelu(x)
        x = self.conv2(x, edge_index)
        x = F.gelu(x)
        x = self.conv3(x, edge_index)
        graph_embedding = global_mean_pool(x, batch)

        # 处理全局特征
        projected_global = self.global_feature_proj(global_features)

        # 1D卷积分支
        global_seq = global_features.unsqueeze(1)  # [batch, 1, features]
        conv_output = self.conv1d(global_seq).squeeze(2)  # [batch, hidden_dim]

        # 拼接特征
        combined = torch.cat([graph_embedding, projected_global, conv_output], dim=1)
        ic50 = self.ic50_head(combined)
        return ic50.squeeze(-1)


class ResidualBlock(nn.Module):
    """带门控机制的残差块"""

    def __init__(self, in_dim, out_dim, dropout=0.2):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.gate = nn.Linear(in_dim, out_dim)
        self.projection = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        gate = torch.sigmoid(self.gate(x))
        out = out * gate
        if self.projection is not None:
            identity = self.projection(identity)
        out += identity
        return F.gelu(out)


class MoleculeFeaturizer:
    """分子特征提取器"""

    def __init__(self, n_bits=2048, radius=2):
        self.n_bits = n_bits
        self.radius = radius
        self.descriptor_names = [
            'MW', 'LogP', 'HBA', 'HBD', 'RotatableBonds',
            'TPSA', 'HeavyAtomCount', 'RingCount'
        ]
        self.scaler = None
        self.robust_scaler = None
        self.atom_feature_dim = None

    def calculate_descriptors(self, mol):
        if mol is None:
            return np.zeros(len(self.descriptor_names))

        try:
            return np.array([
                Descriptors.MolWt(mol),
                Crippen.MolLogP(mol),
                Lipinski.NumHAcceptors(mol),
                Lipinski.NumHDonors(mol),
                Lipinski.NumRotatableBonds(mol),
                MolSurf.TPSA(mol),
                Lipinski.HeavyAtomCount(mol),
                Lipinski.RingCount(mol)
            ], dtype=np.float32)
        except:
            return np.zeros(len(self.descriptor_names))

    def atom_features(self, atom):
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetHybridization().real,
            int(atom.GetIsAromatic()),
            atom.GetTotalNumHs(),
            atom.GetImplicitValence(),
            atom.GetExplicitValence(),
            atom.GetMass(),
            atom.GetTotalValence()
        ]
        atom_symbol = atom.GetSymbol()
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'Other']
        features.extend([1 if t == atom_symbol or (t == 'Other' and atom_symbol not in atom_types[:-1]) else 0
                         for t in atom_types])
        hybrid_types = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
                        Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
                        Chem.HybridizationType.SP3D2, Chem.HybridizationType.OTHER]
        features.extend([1 if atom.GetHybridization() == ht else 0 for ht in hybrid_types])
        return np.array(features, dtype=np.float32)

    def mol_to_graph_data(self, mol):
        if mol is None:
            return None
        try:
            mol = Chem.AddHs(mol)
            atom_features = []
            for atom in mol.GetAtoms():
                features = self.atom_features(atom)
                atom_features.append(features)
                if self.atom_feature_dim is None:
                    self.atom_feature_dim = len(features)

            edge_index = []
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                edge_index.extend([(i, j), (j, i)])

            if not edge_index:
                edge_index = np.zeros((0, 2), dtype=np.int64)
            else:
                edge_index = np.array(edge_index, dtype=np.int64).T

            return {
                'x': torch.tensor(np.array(atom_features), dtype=torch.float),
                'edge_index': torch.tensor(edge_index, dtype=torch.long)
            }
        except:
            return None

    def featurize(self, smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, self.n_bits)
            fp_array = np.zeros(self.n_bits, dtype=np.int8)
            AllChem.DataStructs.ConvertToNumpyArray(fp, fp_array)
            descriptors = self.calculate_descriptors(mol)

            # 检查特征值是否有效
            if np.any(np.isnan(descriptors)):
                print(f"警告: 分子 {smiles} 的描述符包含NaN值，使用零值替代")
                descriptors = np.zeros_like(descriptors)

            graph_data = self.mol_to_graph_data(mol)
            return {
                'smiles': smiles,
                'fingerprint': fp_array,
                'descriptors': descriptors,
                'graph': graph_data
            }
        except:
            return None


class MoleculeDataset(Dataset):
    def __init__(self, file_input, featurizer, has_label=True,
                 smiles_column='CanonicalSMILES', label_column='Bioactivity'):
        self.featurizer = featurizer
        self.has_label = has_label
        self.data_list = []
        self.smiles_list = []

        try:
            print(f"正在读取文件: {os.path.basename(file_input)}")
            self.df = pd.read_csv(file_input)
            self.df.columns = self.df.columns.str.strip()

            # 处理可能的列名变体 - 更健壮的列名检测
            if smiles_column not in self.df.columns:
                possible_smiles_columns = ['CanonicalSmiles', 'SMILES', 'smiles', 'Canonical SMILES']
                found = False
                for name in possible_smiles_columns:
                    if name in self.df.columns:
                        smiles_column = name
                        print(f"使用替代SMILES列名: {name}")
                        found = True
                        break
                if not found:
                    print(f"警告: 未找到SMILES列，使用第一列作为SMILES")
                    smiles_column = self.df.columns[0]

            self.raw_smiles_list = self.df[smiles_column].tolist()

            # 更健壮的标签列检测
            if has_label:
                if label_column not in self.df.columns:
                    possible_label_columns = ['pIC50', 'IC50', 'Bioactivity', 'Activity', 'Value', 'Label']
                    found = False
                    for name in possible_label_columns:
                        if name in self.df.columns:
                            label_column = name
                            print(f"使用替代标签列名: {name}")
                            found = True
                            break
                    if not found:
                        print(f"警告: 未找到标签列，使用虚拟标签")
                        self.labels = np.zeros(len(self.df), dtype=np.float32)
                    else:
                        print("正在清洗生物活性数据...")
                        self.df[label_column] = self.df[label_column].apply(self.clean_bioactivity)
                        self.df = self.df.dropna(subset=[label_column])
                        ic50_values = self.df[label_column].values.astype(np.float32)
                        ic50_values[ic50_values <= 0] = 1e-9
                        self.labels = -np.log10(ic50_values)
                        print(f"有效标签数: {len(self.labels)}")
                else:
                    print("正在清洗生物活性数据...")
                    self.df[label_column] = self.df[label_column].apply(self.clean_bioactivity)
                    self.df = self.df.dropna(subset=[label_column])
                    ic50_values = self.df[label_column].values.astype(np.float32)
                    ic50_values[ic50_values <= 0] = 1e-9
                    self.labels = -np.log10(ic50_values)
                    print(f"有效标签数: {len(self.labels)}")
            else:
                self.labels = np.zeros(len(self.df), dtype=np.float32)
                print("未找到标签列，使用虚拟标签")

            self._extract_valid_molecules()
        except Exception as e:
            print(f"读取文件错误: {str(e)}")
            self.df = pd.DataFrame()

    @staticmethod
    def clean_bioactivity(bioactivity_str):
        try:
            # 处理科学计数法
            if isinstance(bioactivity_str, str) and 'e' in bioactivity_str.lower():
                return float(bioactivity_str)

            # 处理常规数值
            s = re.sub(r'[^0-9eE\.\+\-]', '', str(bioactivity_str))
            return float(s) if s else np.nan
        except:
            return np.nan

    def _extract_valid_molecules(self):
        print(f"正在处理 {len(self.raw_smiles_list)} 个分子...")
        start_time = time.time()
        valid_count = 0

        for idx, smile in enumerate(tqdm(self.raw_smiles_list, desc="分子特征提取")):
            try:
                feat_dict = self.featurizer.featurize(smile)
                if feat_dict is None or feat_dict['graph'] is None:
                    continue

                global_features = np.concatenate([feat_dict['fingerprint'], feat_dict['descriptors']])

                # 检查全局特征是否有效
                if np.any(np.isnan(global_features)):
                    print(f"警告: 分子 {smile} 的全局特征包含NaN值，跳过")
                    continue

                data = Data(
                    x=feat_dict['graph']['x'],
                    edge_index=feat_dict['graph']['edge_index'],
                    global_features=torch.tensor(global_features, dtype=torch.float),
                    smiles=smile
                )

                if self.has_label and idx < len(self.labels):
                    data.y = torch.tensor([self.labels[idx]], dtype=torch.float)
                else:
                    data.y = torch.tensor([0.0], dtype=torch.float)

                self.data_list.append(data)
                self.smiles_list.append(smile)
                valid_count += 1
            except Exception as e:
                print(f"处理分子 {smile} 时出错: {str(e)}")
                continue

        elapsed = time.time() - start_time
        print(f"完成! 有效分子: {valid_count}/{len(self.raw_smiles_list)} 耗时: {elapsed:.2f}秒")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def fit_descriptor_scaler(self):
        if not self.data_list:
            return None

        print("正在训练描述符标准化器...")
        all_descriptors = []
        fp_len = self.featurizer.n_bits

        for data in self.data_list:
            descriptors = data.global_features[fp_len:].numpy()
            all_descriptors.append(descriptors)

        all_descriptors = np.array(all_descriptors)

        # 使用稳健缩放器处理极端值
        self.featurizer.robust_scaler = RobustScaler()
        self.featurizer.robust_scaler.fit(all_descriptors)

        # 然后使用标准缩放器
        self.featurizer.scaler = StandardScaler()
        self.featurizer.scaler.fit(self.featurizer.robust_scaler.transform(all_descriptors))

        print("描述符标准化器训练完成")
        return self.featurizer.scaler

    def transform_descriptors(self):
        if not self.data_list or self.featurizer.scaler is None or self.featurizer.robust_scaler is None:
            return

        print("正在应用描述符标准化...")
        fp_len = self.featurizer.n_bits

        # 收集所有描述符
        all_descriptors = []
        for data in self.data_list:
            descriptors = data.global_features[fp_len:].numpy()
            all_descriptors.append(descriptors)

        # 批量转换
        all_descriptors = np.array(all_descriptors)
        robust_scaled = self.featurizer.robust_scaler.transform(all_descriptors)
        transformed_desc = self.featurizer.scaler.transform(robust_scaled)

        # 更新全局特征
        for i, data in enumerate(self.data_list):
            data.global_features = torch.cat([
                data.global_features[:fp_len],
                torch.tensor(transformed_desc[i], dtype=torch.float)
            ])

        print("描述符标准化完成")


def train_epoch(model, device, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    batch_count = 0

    # 使用tqdm显示训练进度
    with tqdm(loader, desc="训练批次", unit="batch") as progress_bar:
        for batch in progress_bar:
            batch = batch.to(device)
            labels = batch.y

            if labels is None:
                continue

            optimizer.zero_grad()
            pred_ic50 = model(batch)

            # 检查模型输出是否有效
            if torch.isnan(pred_ic50).any() or torch.isinf(pred_ic50).any():
                print("警告: 模型输出包含NaN或Inf值!")
                continue

            loss = criterion(pred_ic50, labels.squeeze())

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

            # 更新进度条
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / batch_count if batch_count > 0 else float('nan')


def validate(model, device, loader, criterion):
    model.eval()
    val_loss = 0
    batch_count = 0

    with torch.no_grad():
        # 使用tqdm显示验证进度
        with tqdm(loader, desc="验证批次", unit="batch") as progress_bar:
            for batch in progress_bar:
                batch = batch.to(device)
                labels = batch.y

                if labels is None:
                    continue

                pred_ic50 = model(batch)
                loss = criterion(pred_ic50, labels.squeeze())
                val_loss += loss.item()
                batch_count += 1

                # 更新进度条
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return val_loss / batch_count if batch_count > 0 else float('nan')


def predict(model, device, loader):
    model.eval()
    predictions = []

    with torch.no_grad():
        # 使用tqdm显示预测进度
        with tqdm(loader, desc="预测批次", unit="batch") as progress_bar:
            for batch in progress_bar:
                batch = batch.to(device)
                pred_ic50 = model(batch)
                ic50_values = 10 ** (-pred_ic50.cpu().numpy().flatten())

                for i in range(len(batch.smiles)):
                    predictions.append({
                        'SMILES': batch.smiles[i],
                        'Predicted_IC50': ic50_values[i]
                    })
                progress_bar.set_postfix(predicted=f"{len(predictions)}")

    return pd.DataFrame(predictions)


def filter_candidates(predictions):
    if predictions.empty:
        return pd.DataFrame()

    print("筛选高活性分子(IC50 < 100nM)...")
    high_activity = predictions[predictions['Predicted_IC50'] < 100].copy()

    if high_activity.empty:
        print("未找到高活性分子")
        return pd.DataFrame()

    print(f"找到 {len(high_activity)} 个高活性分子，正在计算骨架...")

    def get_scaffold(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return MurckoScaffold.GetScaffoldForMol(mol)
        except:
            return None

    high_activity['Murcko_Scaffold'] = [get_scaffold(s) for s in high_activity['SMILES']]
    high_activity = high_activity.dropna(subset=['Murcko_Scaffold'])

    print(f"有效骨架分子: {len(high_activity)}")

    high_activity['Scaffold_Hash'] = [Chem.MolToSmiles(m) if m else ''
                                      for m in high_activity['Murcko_Scaffold']]

    print("按骨架分组并选择最佳分子...")
    best_per_scaffold = high_activity.sort_values('Predicted_IC50').groupby('Scaffold_Hash').first().reset_index()
    top_100 = best_per_scaffold.sort_values('Predicted_IC50').head(100)

    print(f"筛选出 {len(top_100)} 个候选分子")
    return top_100[['SMILES', 'Predicted_IC50']]


def main():
    parser = argparse.ArgumentParser(description='HCAR1抑制剂虚拟筛选')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--fp_bits', type=int, default=2048)
    parser.add_argument('--fp_radius', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--hidden_dims', type=str, default="256")
    parser.add_argument('--result_dir', type=str, default='results')
    parser.add_argument('--num_workers', type=int, default=None, help='数据加载器的工作线程数，默认为自动检测')
    args = parser.parse_args()

    base_dir = r"D:\Python&Pytorch learning\ic50\data\hcar1"
    train_file = os.path.join(base_dir, "已知活性.csv")
    unknown_dir = base_dir

    os.makedirs(os.path.join(args.result_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.result_dir, 'candidates'), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ======================== 添加多线程CPU优化 ========================
    if device.type == 'cpu':
        # 自动检测CPU核心数
        num_threads = multiprocessing.cpu_count()
        print(f"检测到 {num_threads} 个CPU线程，启用多线程加速")

        # 设置PyTorch使用所有可用核心
        torch.set_num_interop_threads(num_threads)  # 设置操作间并行
        torch.set_num_threads(num_threads)  # 设置操作内并行

        # 配置环境变量优化底层数学库
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
        os.environ["MKL_NUM_THREADS"] = str(num_threads)

        # 如果未指定num_workers，则设置为逻辑核心数的一半（避免内存不足）
        if args.num_workers is None:
            args.num_workers = max(1, num_threads // 2)
    else:
        # GPU模式下，使用默认设置
        if args.num_workers is None:
            args.num_workers = 0  # GPU通常不需要太多workers
        print("GPU模式，使用默认并行设置")

    print(f"数据加载器使用 {args.num_workers} 个工作线程")
    # ======================== 多线程优化结束 ========================

    featurizer = MoleculeFeaturizer(n_bits=args.fp_bits, radius=args.fp_radius)

    try:
        print(f"\n{'=' * 50}")
        print(f"加载训练数据: {train_file}")
        print(f"{'=' * 50}")
        train_data = MoleculeDataset(
            file_input=train_file,
            featurizer=featurizer,
            smiles_column='CanonicalSMILES',
            label_column='Bioactivity'
        )

        if len(train_data) == 0:
            print("训练数据中没有有效分子")
            return

        print(f"\n有效训练分子数: {len(train_data)}")

        train_data.fit_descriptor_scaler()
        train_data.transform_descriptors()

        train_size = int(0.8 * len(train_data))
        val_size = len(train_data) - train_size
        train_subset, val_subset = random_split(train_data, [train_size, val_size])

        # 使用多线程DataLoader
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True  # 如果使用GPU，可以加速数据传输
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True
        )

        if featurizer.atom_feature_dim is None:
            print("无法确定原子特征维度")
            return

        global_feature_dim = featurizer.n_bits + len(featurizer.descriptor_names)
        model = EnhancedGNN(
            node_dim=featurizer.atom_feature_dim,
            global_feature_dim=global_feature_dim,
            hidden_dim=int(args.hidden_dims.split(',')[0]),
            dropout=args.dropout
        ).to(device)
        print(f"模型初始化完成: 原子维度={featurizer.atom_feature_dim}, 全局维度={global_feature_dim}")

        # 初始化模型权重
        model.apply(init_weights)
        print("模型权重初始化完成")

        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

        best_val_loss = float('inf')
        best_model_path = os.path.join(args.result_dir, 'models', 'best_model.pth')

        print(f"\n{'=' * 50}")
        print(f"开始模型训练 (共 {args.epochs} 个epochs)")
        print(f"{'=' * 50}")
        start_train_time = time.time()

        for epoch in range(args.epochs):
            epoch_start = time.time()
            print(f"\nEpoch {epoch + 1}/{args.epochs}:")

            train_loss = train_epoch(model, device, train_loader, optimizer, criterion)
            val_loss = validate(model, device, val_loader, criterion)
            scheduler.step(val_loss)

            epoch_time = time.time() - epoch_start

            if not np.isnan(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_path)
                print(f"  训练损失={train_loss:.4f}, 验证损失={val_loss:.4f} (最佳) 耗时: {epoch_time:.2f}秒")
            else:
                print(f"  训练损失={train_loss:.4f}, 验证损失={val_loss:.4f} 耗时: {epoch_time:.2f}秒")

        total_train_time = time.time() - start_train_time
        print(f"\n训练完成! 总耗时: {total_train_time:.2f}秒")

        if os.path.exists(best_model_path):
            try:
                print(f"加载最佳模型: {best_model_path}")
                model.load_state_dict(torch.load(best_model_path))
                print("成功加载最佳模型")
            except Exception as e:
                print(f"加载模型出错: {str(e)}")
                print("使用最后一轮训练得到的模型进行预测")
        else:
            print("未找到最佳模型，使用最后一轮训练得到的模型进行预测")

        print(f"\n{'=' * 50}")
        print(f"预测未知分子活性: {unknown_dir}")
        print(f"{'=' * 50}")
        unknown_files = sorted(glob.glob(os.path.join(unknown_dir, 'split_*_cleaned_filtered.csv')))
        print(f"找到 {len(unknown_files)} 个未知分子文件")

        all_predictions = pd.DataFrame()
        start_predict_time = time.time()

        for file in unknown_files:
            print(f"\n处理文件: {os.path.basename(file)}")
            unknown_data = MoleculeDataset(
                file_input=file,
                featurizer=featurizer,
                has_label=False,
                smiles_column='CanonicalSMILES'
            )

            if len(unknown_data) == 0:
                print(f"文件 {file} 中没有有效分子，跳过")
                continue

            if featurizer.scaler and featurizer.robust_scaler:
                unknown_data.transform_descriptors()

            unknown_loader = DataLoader(
                unknown_data,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True
            )
            predictions = predict(model, device, unknown_loader)

            if not predictions.empty:
                all_predictions = pd.concat([all_predictions, predictions], ignore_index=True)
                print(f"预测 {len(predictions)} 个分子")

        total_predict_time = time.time() - start_predict_time
        print(f"\n预测完成! 总耗时: {total_predict_time:.2f}秒")

        if not all_predictions.empty:
            print(f"\n总预测分子数: {len(all_predictions)}")

            print(f"\n{'=' * 50}")
            print("筛选候选分子")
            print(f"{'=' * 50}")
            top_100_candidates = filter_candidates(all_predictions)

            if not top_100_candidates.empty:
                top_100_path = os.path.join(args.result_dir, 'candidates', 'top_100_candidates.csv')
                top_100_candidates.to_csv(top_100_path, index=False)
                print(f"\n保存Top 100候选分子到: {top_100_path}")
                print("\nTop 10候选分子:")
                print(top_100_candidates.head(10).to_string(index=False))
            else:
                print("\n没有找到候选分子")
        else:
            print("\n没有有效的预测结果")

        print("\n虚拟筛选流程完成!")

    except Exception as e:
        print(f"\n主程序错误: {str(e)}")
        print(traceback.format_exc())


if __name__ == "__main__":
    main()