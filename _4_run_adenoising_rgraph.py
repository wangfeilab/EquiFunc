import gc
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import json
import torch
from torch import nn
import matplotlib.pyplot as plt
from torch_geometric.data import Batch
import pandas as pd
import numpy as np
from tqdm import tqdm
from _3_generate_residuefeats import PairGraphDataset
from gvp.models import MR_EquiPPIModel
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader  # 使用 PyG DataLoader
from torch_geometric.nn import global_mean_pool
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, balanced_accuracy_score,
    matthews_corrcoef, average_precision_score
)
import torch.nn as nn
import random
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE


torch.cuda.empty_cache()


device = torch.device("cuda:0")

# # ================== 定义优化的 MutationClassifier ==================

class MutationClassifier(nn.Module):
    def __init__(self, gvp_model):
        super().__init__()
        self.gvp_encoder = gvp_model
        self.fc1 = nn.Linear(912, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, wild_data, mutant_data):
        # 解包 wild_data 和 mutant_data
        h_V_wild, edge_index_wild, h_E_wild, extra_edge_index_wild, extra_h_E_wild, batch_wild = wild_data
        h_V_mutant, edge_index_mutant, h_E_mutant, extra_edge_index_mutant, extra_h_E_mutant, batch_mutant = mutant_data

        # 将解包后的数据传递给 GVP 编码器
        h_wild = self.gvp_encoder(h_V=h_V_wild, edge_index=edge_index_wild, h_E=h_E_wild,
                                  extra_edge_index=extra_edge_index_wild, extra_h_E=extra_h_E_wild)

        h_mutant = self.gvp_encoder(h_V=h_V_mutant, edge_index=edge_index_mutant, h_E=h_E_mutant,
                                    extra_edge_index=extra_edge_index_mutant, extra_h_E=extra_h_E_mutant)

        # 池化和分类逻辑
        h_wild = global_mean_pool(h_wild, batch_wild)  # 使用 batch 信息
        h_mutant = global_mean_pool(h_mutant, batch_mutant)  # 使用 batch 信息
        diff = torch.abs(h_wild - h_mutant)
        combined = torch.cat([h_wild, h_mutant, diff], dim=-1)
        x = self.fc1(combined)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x#【2】


# ================== 绘制训练曲线函数（增加 fold_id 参数） ==================
def plot_training_curves(history, fold_id):
    plt.figure(figsize=(12, 5))

    # 绘制训练和验证损失曲线
    plt.subplot(1, 2, 1)
    if 'train_loss' in history and 'val_loss' in history:
        plt.plot(history['train_loss'], label='Train Loss', marker='o')
        plt.plot(history['val_loss'], label='Val Loss', marker='s')
        plt.title(f'Fold {fold_id} - Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(linestyle='--', alpha=0.7)
        plt.legend()
    else:
        print("警告：未找到损失数据")

    # 绘制验证集指标
    plt.subplot(1, 2, 2)
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    valid_metrics = []
    for metric in metrics_to_plot:
        key = f'val_{metric}'
        if key in history:
            plt.plot(history[key], label=metric.upper(), marker='^')
            valid_metrics.append(metric)
    if valid_metrics:
        plt.title(f'Fold {fold_id} - Validation Metrics')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.ylim(0, 1.05)
        plt.grid(linestyle='--', alpha=0.7)
        plt.legend()
    else:
        print("警告：未找到有效的指标数据")

    # 保存当前fold的训练曲线图
    plt.tight_layout()
    plt.savefig(f'training_metrics_fold{fold_id}.png', dpi=300, bbox_inches='tight')
    plt.close()

# class FocalLoss(nn.Module):
#     def __init__(self, alpha=[0.79, 0.21], gamma=2.0, reduction='mean'):
#         """
#         Focal Loss 损失函数
#         :param alpha: 类别权重因子 [alpha_0, alpha_1]
#         :param gamma: 调节因子 gamma
#         :param reduction: 'mean' 或 'sum'
#         """
#         super(FocalLoss, self).__init__()
#         self.alpha = torch.tensor(alpha).cuda()  # 将 alpha 转为 Tensor 并移动到 GPU
#         self.gamma = gamma
#         self.reduction = reduction
#
#     def forward(self, inputs, targets):
#         # 计算 softmax 概率
#         inputs_softmax = F.softmax(inputs, dim=1)
#         targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()
#
#         # 计算每个类别的权重 alpha_t
#         alpha_t = self.alpha[targets]
#
#         # 计算 p_t，即模型对正确类别的预测概率
#         p_t = (inputs_softmax * targets_one_hot).sum(dim=1)
#
#         # 计算 focal loss
#         loss = -alpha_t * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-9)
#
#         # 选择损失计算方式
#         if self.reduction == 'mean':
#             return loss.mean()
#         elif self.reduction == 'sum':
#             return loss.sum()
#         else:
#             return loss

# # 加载过采样后的数据
# def load_fold_data(split_path, dataset_device="cpu"):
#     # 读取包含 fold_idx、train、val 信息的 JSON 文件
#     with open(split_path, 'r') as f:
#         fold_json = json.load(f)
#
#     # 用 PairGraphDataset 加载完整图数据对
#     dataset = PairGraphDataset("/data1/zhangjinbo/project/test_GVP/Test_protein_data/data/mutation_pairs.jsonl",
#                                device=dataset_device)
#
#     def _filter_pairs(pair_set):
#         filtered = []
#         for pair in dataset.pairs:
#             wild_name = pair['wild'].name.strip().lower()
#             mutant_name = pair['mutant'].name.strip().lower()
#             if any((wild_name == p["wild"].strip().lower() and mutant_name == p["mutant"].strip().lower()) for p in
#                    pair_set):
#                 filtered.append(pair)
#         return filtered
#
#     fold_data = []
#     for fold_entry in fold_json:
#         if isinstance(fold_entry, dict):
#             fold_idx = fold_entry["fold_idx"]
#             train_raw = fold_entry["train"]
#             val_raw = fold_entry["val"]
#             train_set = _filter_pairs(train_raw)
#             val_set = _filter_pairs(val_raw)
#             print(f"Fold {fold_idx}: Train set size = {len(train_set)}, Val set size = {len(val_set)}")
#
#             # Apply SMOTE on the training data
#             # Extract the features and labels for SMOTE
#             X_train = [pair['wild'] for pair in train_set] + [pair['mutant'] for pair in
#                                                               train_set]  # Feature vector for SMOTE
#             y_train = [pair['label'] for pair in train_set]  # Corresponding labels
#
#             # Convert to numpy arrays
#             # 如果 X_train 是一个 list，包含 PyTorch tensors：
#             X_train = torch.stack(X_train).cpu().numpy()  # 假设 X_train 是一个 list，里面包含多个 tensor
#
#             y_train = np.array(y_train).cpu().numpy()
#
#             # Apply SMOTE
#             smote = SMOTE(sampling_strategy='auto', random_state=42)
#             X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
#
#             # You can now use X_train_resampled, y_train_resampled as the over-sampled training data
#             fold_data.append((X_train_resampled, y_train_resampled, val_set, fold_idx))
#
#     return fold_data

# 定义 collate_fn，将图数据批处理并转移到指定设备
def collate_fn(batch):
    main_device = torch.device("cuda:0")  # 与模型设备一致
    # 每个 item 是一个字典，包含 "wild"、"mutant"、"label"
    wild_list = [item["wild"].to(main_device) for item in batch]
    mutant_list = [item["mutant"].to(main_device) for item in batch]
    labels = torch.stack([torch.tensor(item["label"]).to(main_device) for item in batch])
    wild_batch = Batch.from_data_list(wild_list)
    mutant_batch = Batch.from_data_list(mutant_list)
    return {'wild': wild_batch, 'mutant': mutant_batch, 'label': labels}


# 加载 JSON 中每折数据，并利用 PairGraphDataset 中的图对进行过滤
def load_fold_data(split_path, dataset_device="cpu"):
    # 读取包含 fold_idx、train、val 信息的 JSON 文件（例如 pretraining_chain_set_WT_segmentation_5fold_12.jsonl）
    with open(split_path, 'r') as f:
        fold_json = json.load(f)

    # ===== 手动设置特征路径（不通过命令行）=====
    # esm2_output_path = "/home/zjb/project/test1-gvp/esm-2/seq-1280/"
    # dssp_output_path = "/home/zjb/project/test1-gvp/dssp/dssp-14/"
    prottrans_output_path = "/home/zjb/project/test1-gvp/prottrans/seq-1080/"


    dataset = PairGraphDataset(
        "/home/zjb/project/test1-gvp/Test_protein_data/data/mutation_pairs.jsonl",
        device=dataset_device,
        # output_esm2=esm2_output_path,
        # output_dssp=dssp_output_path,
        output_prottrans=prottrans_output_path
    )

    # 定义过滤函数：从 dataset.pairs 中筛选出名称匹配的图对
    def _filter_pairs(pair_set):
        filtered = []
        for pair in dataset.pairs:
            # 取出图对象的名称，假设 pair 中 "wild" 和 "mutant" 均为图对象，并有属性 name
            wild_name = pair['wild'].name.strip().lower()
            mutant_name = pair['mutant'].name.strip().lower()
            # 遍历 JSON 文件中当前折的每个数据对，匹配时不区分大小写、去除空格
            if any((wild_name == p["wild"].strip().lower() and mutant_name == p["mutant"].strip().lower()) for p in
                   pair_set):
                filtered.append(pair)
        return filtered

    fold_data = []
    # 遍历 JSON 中每个折的信息
    for fold_entry in fold_json:
        if isinstance(fold_entry, dict):
            fold_idx = fold_entry["fold_idx"]  # 当前折编号
            train_raw = fold_entry["train"]  # JSON 中的原始 train 数据（每个元素是字典，包含 "wild", "mutant", "label"）
            val_raw = fold_entry["val"]
            # 利用 _filter_pairs 将 JSON 中的原始数据对过滤为实际的图对数据
            train_set = _filter_pairs(train_raw)
            val_set = _filter_pairs(val_raw)
            print(f"Fold {fold_idx}: Train set size = {len(train_set)}, Val set size = {len(val_set)}")
            fold_data.append((train_set, val_set, fold_idx))
    return fold_data



# Sigmoid 调整的函数
def sigmoid_adjustment(logits):
    probs = torch.sigmoid(logits)  # 计算概率
    preds = (probs > 0.7).long()  # 使用 0.5 阈值进行二分类
    return preds


# 主训练函数
def main():
    device = torch.device("cuda:0")
    print(f"训练使用: {device}")

    seed = 42  # 全局种子
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # # 假设 MR_EquiPPIModel 和 MutationClassifier 已正确定义
    # base_model = MR_EquiPPIModel(
    #     node_in_dim=(27, 9),
    #     node_h_dim=(256, 16),
    #     edge_in_dim=(32, 1),
    #     edge_h_dim=(32, 1),
    #     num_layers=5,
    #     drop_rate=0.3
    # ).to(device)
    # print("模型参数数量:", len(list(base_model.parameters())))
    #
    # model = MutationClassifier(base_model).to(device)
    #
    # # # 使用 Focal Loss
    # # criterion = FocalLoss(alpha=[0.79, 0.21], gamma=2.0).to(device)
    # # 假设标签1占 80%，标签0占 20%，可以给标签0更高的权重
    # weights = torch.tensor([0.2, 1], device=device)  # 标签0的权重大于标签1
    # criterion = nn.CrossEntropyLoss(weight=weights)
    #
    # optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)#lr=1e-3
    # scheduler = CosineAnnealingLR(optimizer, T_max=100)
    # scaler = GradScaler()


    # JSON 文件包含每折划分信息
    # split_path = "/home/zjb/project/test1-gvp/Test_protein_data/data/pretraining_chain_set_WT_segmentation_5fold_12.jsonl"
    split_path = "/home/zjb/project/test1-gvp/Test_protein_data/data/pretraining_chain_set_WT_segmentation_5fold_12.jsonl"

    fold_data = load_fold_data(split_path, dataset_device=device)

    # 记录一些指标（可根据需要扩展）
    all_auc = []
    all_pr_auc = []  # 记录所有 fold 的 PR AUC
    all_accuracy = []
    all_precision = []
    all_recall = []
    all_f1 = []


    best_auc = 0.0
    best_pr_auc = 0.0  # 记录最佳 PR AUC
    best_accuracy = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_f1 = 0.0


    history = {
        'train_loss': [],  # 训练损失
        'train_accuracy': [],  # 可选，训练集的准确率
        'train_auc': [],  # 可选，训练集的 AUC
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'val_auc': [],
        'val_pr_auc': []
    }

    # 遍历每一折数据进行训练
    for fold_idx, (train_set, val_set, fold_id) in enumerate(fold_data):
        print(f"\n{'=' * 40}\nFold {fold_id}/5\n{'=' * 40}")
        fold_seed = seed # 子种子
        torch.manual_seed(fold_seed)  # 控制模型初始化、数据加载顺序等
        random.seed(fold_seed)  # 控制 Python 内置随机操作
        np.random.seed(fold_seed)  # 控制 NumPy 随机操作


        best_model_path = f"best_model_fold{fold_id}.pt"
        # 假设 MR_EquiPPIModel 和 MutationClassifier 已正确定义
        base_model = MR_EquiPPIModel(
            node_in_dim=(1051, 9),#原始27，esm2为128（原始为1280），protrans为128（原始为1024）,dssp为14
            node_h_dim=(256, 16),
            edge_in_dim=(32, 1),
            edge_h_dim=(32, 1),
            num_layers=5,
            drop_rate=0.3
        ).to(device)
        print("模型参数数量:", len(list(base_model.parameters())))

        model = MutationClassifier(base_model).to(device)

        model.train()

        # # 使用 Focal Loss
        # criterion = FocalLoss(alpha=[0.79, 0.21], gamma=2.0).to(device)
        # 假设标签1占 80%，标签0占 20%，可以给标签0更高的权重
        weights = torch.tensor([0.2, 1.2], device=device)  # 标签0的权重大于标签1
        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)  # lr=1e-3
        scheduler = CosineAnnealingLR(optimizer, T_max=100)  # 重新初始化
        scaler = GradScaler()

        # 使用 DataLoader 加载训练集和验证集，collate_fn 会将图数据批处理
        train_loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=collate_fn,drop_last=True)
        val_loader = DataLoader(val_set, batch_size=4, shuffle=False, collate_fn=collate_fn,drop_last=False)

        #梯度累积
        accumulate_steps = 4  # 这里设置累积多少个 step 后再更新梯度
        optimizer.zero_grad()  # 确保每个 epoch 开始时梯度为 0

        # 在 fold 训练前初始化该 fold 内的最佳指标
        fold_best_auc = -float('inf')
        fold_best_metrics = {}

        for epoch in range(100):
            model.train()
            print(f"\n{'=' * 40}\nEpoch {epoch + 1}/100\n{'=' * 40}")
            train_loss = 0.0
            # with tqdm(train_loader, unit="batch", desc="Training") as tepoch:
            #     for step,batch in tepoch:
            #         wild = batch["wild"]
            #         mutant = batch["mutant"]
            #         labels = batch["label"]
            with tqdm(enumerate(train_loader), unit="batch", total=len(train_loader), desc="Training") as tepoch:
                for step, batch in tepoch:  # ✅ 这样 step 和 batch 都能正确获取
                    wild = batch["wild"]
                    mutant = batch["mutant"]
                    labels = batch["label"]

                    # optimizer.zero_grad()
                    with autocast():
                        wild_input = (
                            (wild.node_s, wild.node_v),
                            wild.edge_index,
                            (wild.edge_s, wild.edge_v),
                            wild.extra_edge_index,
                            (wild.extra_edge_s, wild.extra_edge_v),
                            wild.batch
                        )

                        mutant_input = (
                            (mutant.node_s, mutant.node_v),
                            mutant.edge_index,
                            (mutant.edge_s, mutant.edge_v),
                            mutant.extra_edge_index,
                            (mutant.extra_edge_s, mutant.extra_edge_v),
                            mutant.batch
                        )

                        outputs = model(wild_input, mutant_input)
                        labels = labels.long()
                        labels = labels.to(outputs.device)
                        loss = criterion(outputs, labels) / accumulate_steps  # 2️⃣ 这里除以累积步数
                        # loss = criterion(outputs, labels)

                    # 3️⃣ 反向传播（但不更新梯度）
                    scaler.scale(loss).backward()

                    # 4️⃣ 每 accumulate_steps 次才更新一次梯度
                    if (step + 1) % accumulate_steps == 0 or (step + 1 == len(train_loader)):
                        scaler.step(optimizer)  # 执行优化器更新
                        scaler.update()  # 更新 `GradScaler`
                        optimizer.zero_grad()  # 清空梯度
                    train_loss += loss.item()
                    tepoch.set_postfix(loss=loss.item())

            avg_train_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)
            print(f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}")
            # 更新学习率
            scheduler.step()

            model.eval()
            val_loss = 0.0
            all_preds = []
            all_labels = []
            all_probs = []
            with torch.no_grad(), tqdm(val_loader, unit="batch", desc="Validation") as vepoch:
                for batch in vepoch:
                    wild = batch["wild"]
                    mutant = batch["mutant"]
                    labels = batch["label"].long()  # 确保标签为长整型

                    with autocast():
                        wild_input = (
                            (wild.node_s, wild.node_v),
                            wild.edge_index,
                            (wild.edge_s, wild.edge_v),
                            wild.extra_edge_index,
                            (wild.extra_edge_s, wild.extra_edge_v),
                            wild.batch
                        )

                        mutant_input = (
                            (mutant.node_s, mutant.node_v),
                            mutant.edge_index,
                            (mutant.edge_s, mutant.edge_v),
                            mutant.extra_edge_index,
                            (mutant.extra_edge_s, mutant.extra_edge_v),
                            mutant.batch
                        )

                        outputs = model(wild_input, mutant_input)
                        # 计算 loss
                        loss = criterion(outputs, labels)

                    val_loss += loss.item()

                    # 修改点 1: 使用 softmax 计算类别概率，然后使用 argmax 得到预测类别索引
                    probs = torch.softmax(outputs, dim=1)  # 计算 softmax 概率
                    preds = torch.argmax(probs, dim=1)  # 得到预测类别

                    # 修改点 2: 存储正类概率、预测类别和真实标签（均转换为一维数组）
                    all_probs.extend(probs[:, 1].cpu().numpy())  # 存储正类概率
                    all_preds.extend(preds.cpu().numpy().astype(int))  # 存储预测类别索引
                    all_labels.extend(labels.cpu().numpy().astype(int))  # 存储真实标签

                    vepoch.set_postfix(val_loss=loss.item())

            # 修改点 3: 确保 all_labels 和 all_preds 都是一维数组
            all_labels = np.array(all_labels).flatten()
            all_preds = np.array(all_preds).flatten()
            #         # 修改：确保输出的维度是正确的
            #         probs = torch.sigmoid(outputs)  # 二分类，sigmoid 后是 [batch_size, 1]
            #         preds = (probs > 0.5).long()  # 根据阈值 0.5 进行二分类
            #
            #         # 确保保存的 preds 和 labels 是一维数组
            #         all_probs.extend(probs.cpu().numpy().flatten())  # 存储正类概率
            #         all_preds.extend(preds.cpu().numpy().flatten())  # 存储预测类别
            #         all_labels.extend(labels.cpu().numpy().flatten())  # 存储真实标签
            #
            #         vepoch.set_postfix(val_loss=loss.item())
            #
            #     # 调试：确保 all_labels 和 all_preds 长度一致
            #     print(f"Validation set - all_labels length: {len(all_labels)}")
            #     print(f"Validation set - all_preds length: {len(all_preds)}")
            #
            #     # 确保 all_labels 和 all_preds 都是一维数组
            #     all_labels = np.array(all_labels).flatten()
            #     all_preds = np.array(all_preds).flatten()
            #
            #     print(f"After flattening - all_labels length: {len(all_labels)}")
            #     print(f"After flattening - all_preds length: {len(all_preds)}")
            #
            #     # 计算指标
            #     accuracy = accuracy_score(all_labels, all_preds)

            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch + 1} - Validation Loss: {avg_val_loss:.4f}")
            history['val_loss'].append(avg_val_loss)

            # 计算验证集各项指标
            val_metrics = {
                'accuracy': accuracy_score(all_labels, all_preds),
                'precision': precision_score(all_labels, all_preds),
                'recall': recall_score(all_labels, all_preds),
                'f1': f1_score(all_labels, all_preds),
                'auc': roc_auc_score(all_labels, all_probs),
                'pr_auc': average_precision_score(all_labels, all_probs),  # PR AUC
                'cm': confusion_matrix(all_labels, all_preds)
            }

            history['val_accuracy'].append(val_metrics['accuracy'])
            history['val_precision'].append(val_metrics['precision'])
            history['val_recall'].append(val_metrics['recall'])
            history['val_f1'].append(val_metrics['f1'])
            history['val_auc'].append(val_metrics['auc'])
            history['val_pr_auc'].append(val_metrics['pr_auc'])

            # 打印当前Epoch的验证指标
            print("\n=== Validation Metrics for Current Epoch ===")
            print(f"Epoch {epoch + 1}:")
            print(f"  - Validation Loss: {avg_val_loss:.4f}")
            print(f"  - Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"  - Precision: {val_metrics['precision']:.4f}")
            print(f"  - Recall: {val_metrics['recall']:.4f}")
            print(f"  - F1 Score: {val_metrics['f1']:.4f}")
            print(f"  - AUC: {val_metrics['auc']:.4f}")
            print(f"  - PR AUC: {val_metrics['pr_auc']:.4f}")  # 新增 PR AUC 指标
            print(f"  - Confusion Matrix:\n{val_metrics['cm']}")
            print("=" * 40)

            # # 绘制概率分布直方图
            # if (epoch + 1) % 99 == 0:  # 每 5 个 epoch 画一次
            #     plt.figure(figsize=(8, 5))
            #     plt.hist(all_probs, bins=50, alpha=0.75, color='b', edgecolor='black')
            #     plt.axvline(0.5, color='r', linestyle='dashed', linewidth=2, label='Threshold = 0.6')#默认样本不平衡label='Threshold = 0.5
            #     plt.xlabel("Predicted Probability")
            #     plt.ylabel("Count")
            #     plt.title(f"Probability Distribution - Epoch {epoch + 1}")
            #     plt.legend()
            #     plt.show()

            # # 如果验证集的 AUC 更好，更新最佳模型
            # if val_metrics['auc'] > best_auc:
            #     best_auc = val_metrics['auc']
            #     best_pr_auc = val_metrics['pr_auc']  # 更新最佳 PR AUC
            #     best_accuracy = val_metrics['accuracy']
            #     best_precision = val_metrics['precision']
            #     best_recall = val_metrics['recall']
            #     best_f1 = val_metrics['f1']
            #     torch.save(model.state_dict(), best_model_path)
            #     print(f"🔥 Saved best model with AUC: {best_auc:.4f}")

            # **修改关键点**：如果当前 AUC 比 fold 内之前最好的更好，就更新 fold_best_metrics
            if val_metrics['auc'] > fold_best_auc:
                fold_best_auc = val_metrics['auc']
                fold_best_metrics = val_metrics.copy()
                torch.save(model.state_dict(), best_model_path)  # 保存该 fold 的最佳模型
                print(f"🔥 Saved best model for fold with AUC: {fold_best_auc:.4f}")

            if epoch % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()

        # **修改关键点**：在 fold 训练结束后，保存该 fold 内最佳 epoch 的结果
        all_auc.append(fold_best_metrics['auc'])
        all_accuracy.append(fold_best_metrics['accuracy'])
        all_precision.append(fold_best_metrics['precision'])
        all_recall.append(fold_best_metrics['recall'])
        all_f1.append(fold_best_metrics['f1'])
        all_pr_auc.append(fold_best_metrics['pr_auc'])

        # ======================
        # 计算所有 fold 的平均性能指标
        # ======================
        avg_auc = np.mean(all_auc)
        avg_pr_auc = np.mean(all_pr_auc)
        avg_accuracy = np.mean(all_accuracy)
        avg_precision = np.mean(all_precision)
        avg_recall = np.mean(all_recall)
        avg_f1 = np.mean(all_f1)

        # 单独为当前 fold 绘制并保存训练曲线
        plot_training_curves(history, fold_id)

        # ======================
        # 结果写入文件
        # ======================
        results_file = "results.txt"
        with open(results_file, "a") as f:
            f.write("=== Average Performance Across All Folds ===\n")
            f.write(f"Average AUC: {avg_auc:.4f}\n")
            f.write(f"Average PR AUC: {avg_pr_auc:.4f}\n")
            f.write(f"Average Accuracy: {avg_accuracy:.4f}\n")
            f.write(f"Average Precision: {avg_precision:.4f}\n")
            f.write(f"Average Recall: {avg_recall:.4f}\n")
            f.write(f"Average F1 Score: {avg_f1:.4f}\n\n")

            f.write("=== Best Performance Per Fold ===\n")
            for fold_idx in range(len(all_auc)):
                f.write(f"Fold {fold_idx + 1} - Best AUC: {all_auc[fold_idx]:.4f}\n")
                f.write(f"Fold {fold_idx + 1} - Best PR AUC: {all_pr_auc[fold_idx]:.4f}\n")
                f.write(f"Fold {fold_idx + 1} - Best Accuracy: {all_accuracy[fold_idx]:.4f}\n")
                f.write(f"Fold {fold_idx + 1} - Best Precision: {all_precision[fold_idx]:.4f}\n")
                f.write(f"Fold {fold_idx + 1} - Best Recall: {all_recall[fold_idx]:.4f}\n")
                f.write(f"Fold {fold_idx + 1} - Best F1 Score: {all_f1[fold_idx]:.4f}\n")

        print(f"✅ 结果已保存至 {results_file}")
if __name__ == "__main__":
    main()

#固定数据集
    # ================== 载入数据 (支持 5 折) ==================
    # def collate_fn(batch):
    #     main_device = torch.device("cuda:0")  # 确保与模型设备一致
    #     wild_list = [item["wild"].to(main_device) for item in batch]
    #     mutant_list = [item["mutant"].to(main_device) for item in batch]
    #     labels = torch.stack([item["label"].to(main_device) for item in batch])
    #     wild_batch = Batch.from_data_list(wild_list)
    #     mutant_batch = Batch.from_data_list(mutant_list)
    #     return {'wild': wild_batch, 'mutant': mutant_batch, 'label': labels}
    #
    # def load_fold_data(split_path, dataset_device="cpu"):
    #     train_pairs, val_pairs, test_pairs = load_external_split(split_path)
    #     # dataset = PairGraphDataset("/data1/zhangjinbo/project/test_GVP/Test_protein_data/data/mutation_pairs.jsonl", device=dataset_device)
    #     dataset = PairGraphDataset("/home/zjb/project/test_GVP/Test_protein_data/data/mutation_pairs.jsonl", device=dataset_device)
    #
    #     def _filter_pairs(pair_set):
    #         filtered = []
    #         for pair in dataset.pairs:
    #             wild_name = pair['wild'].name
    #             mutant_name = pair['mutant'].name
    #             if (wild_name, mutant_name) in pair_set:
    #                 filtered.append(pair)
    #         return filtered
    #     train_set = _filter_pairs(train_pairs)
    #     val_set = _filter_pairs(val_pairs)
    #     test_set = _filter_pairs(test_pairs)
    #     train_loader = DataLoader(train_set, batch_size=4, shuffle=True, pin_memory=True, num_workers=4, collate_fn=collate_fn,drop_last=True)
    #     val_loader = DataLoader(val_set, batch_size=4, shuffle=False, pin_memory=True, num_workers=4, collate_fn=collate_fn, drop_last=True)
    #     test_loader = DataLoader(test_set, batch_size=4, shuffle=False, pin_memory=True, num_workers=4, collate_fn=collate_fn, drop_last=True)
    #     return train_loader, val_loader, test_loader
    #
    # def load_external_split(split_path):
    #     try:
    #         with open(split_path, 'r') as f:
    #             split_data = json.load(f)
    #         required_keys = ['train', 'val', 'test1']
    #         for key in required_keys:
    #             if key not in split_data:
    #                 raise KeyError(f"分割文件缺少必要的键: {key}")
    #         train_pairs = {(item['wild'], item['mutant']) for item in split_data['train']}
    #         val_pairs = {(item['wild'], item['mutant']) for item in split_data['val']}
    #         test_pairs = {(item['wild'], item['mutant']) for item in split_data['test1']}
    #         return train_pairs, val_pairs, test_pairs
    #     except FileNotFoundError:
    #         raise FileNotFoundError(f"分割文件未找到: {split_path}")
    #     except json.JSONDecodeError:
    #         raise ValueError(f"分割文件格式错误: {split_path}")
    #     except KeyError as e:
    #         raise KeyError(f"分割文件中的条目缺少字段: {e}")
    #
    #
    # def main():
    #     """ 主训练函数：集成分类指标、进度条和可视化 """
    #     device = torch.device("cuda:0")
    #     print(f"训练使用: {device}")
    #
    #     base_model = MR_EquiPPIModel(
    #         node_in_dim=(27, 9),
    #         node_h_dim=(256, 16),
    #         edge_in_dim=(32, 1),
    #         edge_h_dim=(32, 1),
    #         num_layers=5,
    #         drop_rate=0.1
    #     ).to(device)
    #     print("模型参数数量:", len(list(base_model.parameters())))
    #
    #     # 直接创建 MutationClassifier，不使用 DataParallel
    #     model = MutationClassifier(base_model).to(device)
    #
    #     for module in model.modules():
    #         if hasattr(module, 'gradient_checkpointing'):
    #             module.gradient_checkpointing = True
    #
    #     # 修改为直接使用 model.parameters()
    #     criterion = nn.CrossEntropyLoss(weight=torch.tensor([2.35, 0.634], device=device))
    #     optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    #     scheduler = CosineAnnealingLR(optimizer, T_max=100)
    #     scaler = GradScaler()
    #
    #     split_path = "/home/zjb/project/test_GVP/Test_protein_data/data/pretraining_chain_set_WT_segmentation_5fold_12.jsonl"
    #     # split_path = "/data1/zhangjinbo/project/test_GVP/Test_protein_data/data/pretraining_chain_set_WT_segmentation_5fold_12.jsonl"
    #     train_loader, val_loader, test_loader = load_fold_data(split_path)
    #
    #     best_auc = 0.0
    #     best_model_path = "best_model.pt"  # 只保存一个最佳模型
    #     all_test_metrics = []
    #
    #     for epoch in range(100):
    #         print(f"\n{'=' * 40}\nEpoch {epoch + 1}/100\n{'=' * 40}")
    #         model.train()
    #         torch.cuda.empty_cache()
    #         train_loss = 0.0
    #         #  训练阶段
    #         with tqdm(train_loader, unit="batch", desc="Training") as tepoch:
    #             for batch in tepoch:
    #                 wild = batch["wild"].to(device)
    #                 mutant = batch["mutant"].to(device)
    #                 labels = batch["label"].to(device)
    #
    #                 optimizer.zero_grad()
    #                 with autocast():
    #                     wild_input = (
    #                         (wild.node_s, wild.node_v),  # 节点特征
    #                         wild.edge_index,  # 边索引
    #                         (wild.edge_s, wild.edge_v),  # 边特征
    #                         wild.extra_edge_index,  # 额外的边索引
    #                         (wild.extra_edge_s, wild.extra_edge_v),  # 额外的边特征
    #                         wild.batch  # batch 信息
    #                     )
    #
    #                     mutant_input = (
    #                         (mutant.node_s, mutant.node_v),  # 节点特征
    #                         mutant.edge_index,  # 边索引
    #                         (mutant.edge_s, mutant.edge_v),  # 边特征
    #                         mutant.extra_edge_index,  # 额外的边索引
    #                         (mutant.extra_edge_s, mutant.extra_edge_v),  # 额外的边特征
    #                         mutant.batch  # batch 信息
    #                     )
    #
    #                     # 将格式化后的数据传递给模型
    #                     outputs = model(wild_input, mutant_input)
    #
    #                     labels = labels.long()  # 确保标签是 Long 类型
    #                     loss = criterion(outputs, labels)  # 计算损失
    #                 scaler.scale(loss).backward()
    #                 scaler.step(optimizer)
    #                 scaler.update()
    #                 train_loss += loss.item()
    #                 tepoch.set_postfix(loss=loss.item())
    #                 torch.cuda.empty_cache()
    #
    #         avg_train_loss = train_loss / len(train_loader)
    #         print(f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}")
    #
    #         # 验证阶段
    #         model.eval()
    #         val_loss = 0.0
    #         all_preds = []
    #         all_labels = []
    #         all_probs = []
    #         with torch.no_grad(), tqdm(val_loader, unit="batch", desc="Validation") as vepoch:
    #             for batch in vepoch:
    #                 wild = batch["wild"].to(device)
    #                 mutant = batch["mutant"].to(device)
    #                 labels = batch["label"].to(device)
    #
    #                 optimizer.zero_grad()
    #                 with autocast():
    #                     wild_input = (
    #                         (wild.node_s, wild.node_v),
    #                         wild.edge_index,
    #                         (wild.edge_s, wild.edge_v),
    #                         wild.extra_edge_index,
    #                         (wild.extra_edge_s, wild.extra_edge_v),
    #                         wild.batch
    #                     )
    #
    #                     mutant_input = (
    #                         (mutant.node_s, mutant.node_v),
    #                         mutant.edge_index,
    #                         (mutant.edge_s, mutant.edge_v),
    #                         mutant.extra_edge_index,
    #                         (mutant.extra_edge_s, mutant.extra_edge_v),
    #                         mutant.batch
    #                     )
    #
    #                     outputs = model(wild_input, mutant_input)
    #
    #                     labels = labels.long()
    #                     loss = criterion(outputs, labels)
    #                 val_loss += loss.item()
    #                 probs = torch.softmax(outputs, dim=1)[:, 1]
    #                 preds = (probs > 0.5).int()
    #                 all_probs.extend(probs.cpu().numpy())
    #                 all_preds.extend(preds.cpu().numpy())
    #                 all_labels.extend(labels.cpu().numpy())
    #                 vepoch.set_postfix(val_loss=loss.item())
    #
    #         avg_val_loss = val_loss / len(val_loader)
    #         print(f"Epoch {epoch + 1} - Validation Loss: {avg_val_loss:.4f}")
    #
    #         val_metrics = {
    #             'accuracy': accuracy_score(all_labels, all_preds),
    #             'precision': precision_score(all_labels, all_preds),
    #             'recall': recall_score(all_labels, all_preds),
    #             'f1': f1_score(all_labels, all_preds),
    #             'auc': roc_auc_score(np.array(all_labels), np.array(all_probs)),
    #             'cm': confusion_matrix(all_labels, all_preds)
    #         }
    #
    #         #  保存最佳模型（只保存一个最佳模型）
    #         if val_metrics['auc'] > best_auc:
    #             best_auc = val_metrics['auc']
    #             # 仅保存最佳模型
    #             torch.save(model.state_dict(), best_model_path)
    #             print(f"🔥 Saved best model with AUC: {best_auc:.4f}")
    #
    #         # 测试阶段（评估）
    #         scheduler.step()
    #         model.load_state_dict(torch.load(best_model_path))
    #         model.eval()
    #         test_loss = 0.0
    #         test_preds = []
    #         test_labels = []
    #         test_probs = []
    #         with torch.no_grad(), tqdm(test_loader, unit="batch", desc="Testing") as tepoch:
    #             for batch in tepoch:
    #                 wild = batch["wild"].to(device)
    #                 mutant = batch["mutant"].to(device)
    #                 labels = batch["label"].to(device)
    #
    #                 with autocast():
    #                     wild_input = (
    #                         (wild.node_s, wild.node_v),
    #                         wild.edge_index,
    #                         (wild.edge_s, wild.edge_v),
    #                         wild.extra_edge_index,
    #                         (wild.extra_edge_s, wild.extra_edge_v),
    #                         wild.batch
    #                     )
    #
    #                     mutant_input = (
    #                         (mutant.node_s, mutant.node_v),
    #                         mutant.edge_index,
    #                         (mutant.edge_s, mutant.edge_v),
    #                         mutant.extra_edge_index,
    #                         (mutant.extra_edge_s, mutant.extra_edge_v),
    #                         mutant.batch
    #                     )
    #
    #                     outputs = model(wild_input, mutant_input)
    #                     labels = labels.long()
    #                     loss = criterion(outputs, labels)
    #                 test_loss += loss.item()
    #                 probs = torch.softmax(outputs, dim=1)[:, 1]
    #                 preds = (probs > 0.5).int()
    #                 test_probs.extend(probs.cpu().numpy())
    #                 test_preds.extend(preds.cpu().numpy())
    #                 test_labels.extend(labels.cpu().numpy())
    #                 tepoch.set_postfix(test_loss=loss.item())
    #
    #         test_accuracy = accuracy_score(test_labels, test_preds)
    #         test_precision = precision_score(test_labels, test_preds)
    #         test_recall = recall_score(test_labels, test_preds)
    #         test_f1 = f1_score(test_labels, test_preds)
    #         test_auc = roc_auc_score(test_labels, test_probs)
    #
    #         # 打印测试结果
    #         print(f"Epoch {epoch + 1} - Test Results:")
    #         print(f"Accuracy: {test_accuracy:.4f}")
    #         print(f"Precision: {test_precision:.4f}")
    #         print(f"Recall: {test_recall:.4f}")
    #         print(f"F1 Score: {test_f1:.4f}")
    #         print(f"AUC: {test_auc:.4f}")
    #
    #         # 记录每次测试的结果
    #         all_test_metrics.append({
    #             'epoch': epoch + 1,
    #             'accuracy': test_accuracy,
    #             'precision': test_precision,
    #             'recall': test_recall,
    #             'f1': test_f1,
    #             'auc': test_auc
    #         })
    #
    #     # 最终结果
    #     avg_test_metrics = {
    #         'accuracy': np.mean([metrics['accuracy'] for metrics in all_test_metrics]),
    #         'precision': np.mean([metrics['precision'] for metrics in all_test_metrics]),
    #         'recall': np.mean([metrics['recall'] for metrics in all_test_metrics]),
    #         'f1': np.mean([metrics['f1'] for metrics in all_test_metrics]),
    #         'auc': np.mean([metrics['auc'] for metrics in all_test_metrics]),
    #     }
    #
    #     print("\n=== 最优模型测试结果 ===")
    #     print(f"Best AUC: {best_auc:.4f}")
    #     print(f"Best Metrics: {all_test_metrics[np.argmax([metrics['auc'] for metrics in all_test_metrics])]}")
    #
    #     print("\n=== 平均测试结果 ===")
    #     print(f"Average Accuracy: {avg_test_metrics['accuracy']:.4f}")
    #     print(f"Average Precision: {avg_test_metrics['precision']:.4f}")
    #     print(f"Average Recall: {avg_test_metrics['recall']:.4f}")
    #     print(f"Average F1 Score: {avg_test_metrics['f1']:.4f}")
    #     print(f"Average AUC: {avg_test_metrics['auc']:.4f}")
    #
    #
    # if __name__ == "__main__":
    #     main()
