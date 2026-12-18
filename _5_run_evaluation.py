import gc
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import json
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

from _3_generate_residuefeats import PairGraphDataset
from gvp.models import MR_EquiPPIModel
from _4_run_adenoising_rgraph import (
    MutationClassifier, MutationDataset, CombinedDataset, collate_fn
)

device = torch.device("cuda:0")
print(f"使用设备: {device}")

# ========= 数据路径配置 =========
pair_jsonl_path ="/data1/zhangjinbo/project/test_GVP/test/test_mutation_pairs.jsonl"
csv_path = "/data1/zhangjinbo/project/test_GVP/test/CACNA1A.csv"
wild_embed_dir ="/data1/zhangjinbo/project/protrans/naca(1024)/"
mutant_embed_dir ="/data1/zhangjinbo/project/protrans/NaCa_mutant_1000(1024)/"
window_size = 61

# ✅ 这是只包含 fold_idx==6 的测试划分文件
test_fold6_jsonl ="/data1/zhangjinbo/project/test_GVP/test/CACNA1A_fold6_testset.jsonl"

# ========= 加载数据集 =========
pair_dataset = PairGraphDataset(pair_jsonl_path, device=device)
mutation_dataset = MutationDataset(csv_path, wild_embed_dir, mutant_embed_dir, window_size, device=device)
combined_dataset = CombinedDataset(pair_dataset, mutation_dataset, pair_jsonl_path, device)

# ========= 加载测试划分（只含 fold_idx == 6） =========
# ========= 加载测试划分（只含 fold_idx == 6） =========
with open(test_fold6_jsonl, 'r') as f:
    fold_entry = json.load(f)

assert fold_entry['fold_idx'] == 6, f"fold_idx 不为 6，而是 {fold_entry['fold_idx']}"
test_pairs = fold_entry['val']

print(f"✅ 加载测试集样本数: {len(test_pairs)}")


# ========= 获取索引 =========
all_names = [
    (item["wild_name"].strip().lower(), item["mut_name"].strip().lower())
    for item in combined_dataset
]
test_indices = []
for pair in test_pairs:
    wild = pair["wild"].strip().lower()
    mut = pair["mutant"].strip().lower()
    if (wild, mut) in all_names:
        test_indices.append(all_names.index((wild, mut)))
print(f"✅ 加载测试集样本数: {len(test_indices)}")

# ========= 构建测试集 loader =========
test_loader = DataLoader(
    Subset(combined_dataset, test_indices),
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn
)
# ========= 依次测试 Fold 1-5 模型 =========
thresholds = [0.1 * i for i in range(1, 10)]  # 阈值 0.1~0.9
results = []          # 存每个 fold 最佳阈值
all_threshold_results = {}  # 存每个 fold 每个阈值的结果

for fold_id in range(1, 6):
    model_path = f"/data1/zhangjinbo/project/test_GVP/test/best_model_fold{fold_id}.pt"
    print(f"\n📦 测试 Fold {fold_id} 模型: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ 模型不存在，跳过。")
        continue

    gvp_model = MR_EquiPPIModel(
        node_in_dim=(27, 9),
        node_h_dim=(256, 16),
        edge_in_dim=(32, 1),
        edge_h_dim=(32, 1),
        num_layers=5,
        drop_rate=0.3
    ).to(device)
    model = MutationClassifier(gvp_model).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_probs, all_labels = [], []

    # 先计算所有输出概率
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Evaluating Fold {fold_id}"):
            wild = batch["wild"]
            mutant = batch["mutant"]
            wild_seq = batch["wild_seq_embed"]
            mutant_seq = batch["mutant_seq_embed"]
            labels = batch["label"].long().to(device)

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

            outputs = model(wild_input, mutant_input, wild_seq, mutant_seq)
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    # 针对不同阈值计算指标
    best_acc = -1
    best_metrics = None
    best_threshold = None
    fold_threshold_results = []  # 保存每个阈值的指标

    for th in thresholds:
        preds = (np.array(all_probs) > th).astype(int)
        metrics = {
            "fold": fold_id,
            "threshold": th,
            "accuracy": accuracy_score(all_labels, preds),
            "precision": precision_score(all_labels, preds, zero_division=0),
            "recall": recall_score(all_labels, preds, zero_division=0),
            "f1": f1_score(all_labels, preds, zero_division=0),
            "auc": roc_auc_score(all_labels, all_probs),
            "ap": average_precision_score(all_labels, all_probs)
        }

        fold_threshold_results.append(metrics)

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_metrics = metrics
            best_threshold = th

    results.append(best_metrics)
    all_threshold_results[fold_id] = fold_threshold_results

    print(f"✅ Fold {fold_id} 最佳阈值: {best_threshold:.2f}")
    for k, v in best_metrics.items():
        if k not in ["fold", "threshold"]:
            print(f"  {k.upper()}: {v:.4f}")

# ========= 汇总平均 ± 标准差 =========
metric_names = ["accuracy", "precision", "recall", "f1", "auc", "ap"]
summary = {}
for metric in metric_names:
    values = [r[metric] for r in results]
    mean = np.mean(values)
    std = np.std(values)
    summary[metric] = (mean, std)

# ========= 保存结果到文件 =========
with open("fold6_test_summary.txt", "w") as f:
    f.write("📊 各折测试结果（最佳阈值）:\n")
    for r in results:
        f.write(f"Fold {r['fold']} (Threshold={r['threshold']:.2f}):\n")
        for k, v in r.items():
            if k not in ["fold", "threshold"]:
                f.write(f"  {k.upper()}: {v:.4f}\n")
        f.write("\n")

    f.write("\n📊 各折阈值 0.1-0.9 的完整结果:\n")
    for fold_id, fold_results in all_threshold_results.items():
        f.write(f"Fold {fold_id}:\n")
        for r in fold_results:
            f.write(f"  Threshold={r['threshold']:.2f}: ")
            for k, v in r.items():
                if k not in ["fold", "threshold"]:
                    f.write(f"{k.upper()}={v:.4f} ")
            f.write("\n")
        f.write("\n")

    f.write("\n📈 平均 ± 标准差:\n")
    for k, (mean, std) in summary.items():
        f.write(f"{k.upper()} = {mean:.4f} ± {std:.4f}\n")

print("✅ 结果已保存至 fold6_test_summary.txt")



# import copy
# import os
# import json
# import gc
# import os
#
# from sklearn.model_selection import train_test_split
#
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# import pandas as pd
# import torch
# import numpy as np
# from tqdm import tqdm
# from torch.utils.data import Subset
# from torch_geometric.loader import DataLoader
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, average_precision_score
# )
#
# from _3_generate_residuefeats import PairGraphDataset
# from gvp.models import MR_EquiPPIModel
# from _4_run_adenoising_rgraph import (
#     MutationClassifier, MutationDataset, CombinedDataset, collate_fn
# )
#
# device = torch.device("cuda:0")
# print(f"使用设备: {device}")
#
# # ========= 数据路径配置 =========
# pair_jsonl_path = "/data1/zhangjinbo/project/test_GVP/temp/test_mutation_pairs.jsonl"
# csv_path = "/data1/zhangjinbo/project/test_GVP/temp/NaCa_with_mutant.csv"
# wild_embed_dir = "/data1/zhangjinbo/project/protrans/naca(1024)/"
# mutant_embed_dir = "/data1/zhangjinbo/project/protrans/NaCa_mutant_1000(1024)/"
# window_size = 61
#
# # ========= 加载数据集 =========
# pair_dataset = PairGraphDataset(pair_jsonl_path, device=device)
# mutation_dataset = MutationDataset(csv_path, wild_embed_dir, mutant_embed_dir, window_size, device=device)
# combined_dataset = CombinedDataset(pair_dataset, mutation_dataset, pair_jsonl_path, device)
#
# # ========= 加载CSV数据 =========
# df = pd.read_csv(csv_path)
#
# # 获取所有基因的唯一列表
# genes = df['GeneSymbol'].unique()
#
# num_epochs = 10
# num_repeats = 5
# results = []
#
# for gene in genes:
#     print(f"\n📦 测试基因: {gene}")
#
#     # === 数据划分 ===
#     test_data = df[df['GeneSymbol'] == gene]
#     train_data = df[df['GeneSymbol'] != gene]
#
#     all_names = [
#         (item["wild_name"].strip().lower(), item["mut_name"].strip().lower())
#         for item in combined_dataset
#     ]
#
#     train_indices, test_indices = [], []
#     for pair in train_data.itertuples():
#         wild, mut = pair.wild.strip().lower(), pair.mutant.strip().lower()
#         if (wild, mut) in all_names:
#             train_indices.append(all_names.index((wild, mut)))
#     for pair in test_data.itertuples():
#         wild, mut = pair.wild.strip().lower(), pair.mutant.strip().lower()
#         if (wild, mut) in all_names:
#             test_indices.append(all_names.index((wild, mut)))
#
#     print(f"✅ 训练集样本数: {len(train_indices)} | 测试集样本数: {len(test_indices)}")
#
#     def make_loader(indices, batch_size=2, shuffle=True, drop_last=False):
#         return DataLoader(
#             Subset(combined_dataset, indices),
#             batch_size=batch_size,
#             shuffle=shuffle,
#             collate_fn=collate_fn,
#             drop_last=drop_last
#         )
#
#     test_loader = make_loader(test_indices, shuffle=False)
#
#     # ===== 存储每次 repeat 的测试结果 =====
#     repeat_acc, repeat_auc, repeat_ap = [], [], []
#
#     for repeat in range(num_repeats):
#         print(f"\n🌀 Repeat {repeat+1}/{num_repeats}")
#
#         tr_idx, val_idx = train_test_split(train_indices, test_size=0.2, random_state=repeat)
#         train_loader = make_loader(tr_idx, drop_last=True)
#         val_loader = make_loader(val_idx, shuffle=False)
#
#         # 新模型
#         gvp_model = MR_EquiPPIModel(
#             node_in_dim=(27, 9),
#             node_h_dim=(256, 16),
#             edge_in_dim=(32, 1),
#             edge_h_dim=(32, 1),
#             num_layers=5,
#             drop_rate=0.3
#         ).to(device)
#         model = MutationClassifier(gvp_model).to(device)
#         optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
#         criterion = torch.nn.BCEWithLogitsLoss()
#
#         best_val_acc = 0.0
#         best_thr = 0.5
#         best_model_state = None
#
#         # === 每个epoch训练 + 验证 ===
#         for epoch in range(num_epochs):
#             model.train()
#             running_loss = 0
#             for batch in train_loader:
#                 wild, mutant = batch["wild"], batch["mutant"]
#                 wild_seq, mutant_seq = batch["wild_seq_embed"], batch["mutant_seq_embed"]
#                 labels = batch["label"].float().to(device)
#
#                 outputs = model(
#                     ((wild.node_s, wild.node_v), wild.edge_index, (wild.edge_s, wild.edge_v),
#                      wild.extra_edge_index, (wild.extra_edge_s, wild.extra_edge_v), wild.batch),
#                     ((mutant.node_s, mutant.node_v), mutant.edge_index, (mutant.edge_s, mutant.edge_v),
#                      mutant.extra_edge_index, (mutant.extra_edge_s, mutant.extra_edge_v), mutant.batch),
#                     wild_seq, mutant_seq
#                 )
#
#                 loss = criterion(outputs.squeeze(), labels)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 running_loss += loss.item()
#
#             # === 验证阶段 ===
#             model.eval()
#             val_probs, val_labels = [], []
#             with torch.no_grad():
#                 for batch in val_loader:
#                     wild, mutant = batch["wild"], batch["mutant"]
#                     wild_seq, mutant_seq = batch["wild_seq_embed"], batch["mutant_seq_embed"]
#                     labels = batch["label"].float().to(device)
#                     outputs = model(
#                         ((wild.node_s, wild.node_v), wild.edge_index, (wild.edge_s, wild.edge_v),
#                          wild.extra_edge_index, (wild.extra_edge_s, wild.extra_edge_v), wild.batch),
#                         ((mutant.node_s, mutant.node_v), mutant.edge_index, (mutant.edge_s, mutant.edge_v),
#                          mutant.extra_edge_index, (mutant.extra_edge_s, mutant.extra_edge_v), mutant.batch),
#                         wild_seq, mutant_seq
#                     )
#                     val_probs.extend(torch.sigmoid(outputs).cpu().numpy())
#                     val_labels.extend(labels.cpu().numpy())
#
#             best_acc_epoch, best_thr_epoch = 0, 0.5
#             for thr in np.arange(0.0, 1.05, 0.05):
#                 preds = (np.array(val_probs) > thr).astype(int)
#                 acc = accuracy_score(val_labels, preds)
#                 if acc > best_acc_epoch:
#                     best_acc_epoch, best_thr_epoch = acc, thr
#
#             print(f"  Epoch {epoch+1}/{num_epochs}, Loss={running_loss/len(train_loader):.4f}, ValACC={best_acc_epoch:.4f}, Thr={best_thr_epoch:.2f}")
#
#             if best_acc_epoch > best_val_acc:
#                 best_val_acc = best_acc_epoch
#                 best_thr = best_thr_epoch
#                 best_model_state = copy.deepcopy(model.state_dict())
#
#         print(f"🧩 Repeat {repeat+1} 最佳验证ACC={best_val_acc:.4f} 阈值={best_thr:.2f}")
#
#         # === 用该repeat最佳模型评估测试集 ===
#         model.load_state_dict(best_model_state)
#         model.eval()
#         test_probs, test_labels = [], []
#         with torch.no_grad():
#             for batch in test_loader:
#                 wild, mutant = batch["wild"], batch["mutant"]
#                 wild_seq, mutant_seq = batch["wild_seq_embed"], batch["mutant_seq_embed"]
#                 labels = batch["label"].float().to(device)
#                 outputs = model(
#                     ((wild.node_s, wild.node_v), wild.edge_index, (wild.edge_s, wild.edge_v),
#                      wild.extra_edge_index, (wild.extra_edge_s, wild.extra_edge_v), wild.batch),
#                     ((mutant.node_s, mutant.node_v), mutant.edge_index, (mutant.edge_s, mutant.edge_v),
#                      mutant.extra_edge_index, (mutant.extra_edge_s, mutant.extra_edge_v), mutant.batch),
#                     wild_seq, mutant_seq
#                 )
#                 test_probs.extend(torch.sigmoid(outputs).cpu().numpy())
#                 test_labels.extend(labels.cpu().numpy())
#
#         preds_final = (np.array(test_probs) > best_thr).astype(int)
#         acc = accuracy_score(test_labels, preds_final)
#         auc = roc_auc_score(test_labels, test_probs)
#         ap = average_precision_score(test_labels, test_probs)
#         print(f"  ✅ Repeat {repeat+1} 测试ACC={acc:.4f}, AUC={auc:.4f}, AUPR={ap:.4f}")
#
#         repeat_acc.append(acc)
#         repeat_auc.append(auc)
#         repeat_ap.append(ap)
#
#     # === 计算平均 ± 标准差 ===
#     mean_acc, std_acc = np.mean(repeat_acc), np.std(repeat_acc)
#     mean_auc, std_auc = np.mean(repeat_auc), np.std(repeat_auc)
#     mean_ap, std_ap = np.mean(repeat_ap), np.std(repeat_ap)
#
#     print(f"\n🏆 Gene {gene} 测试ACC = {mean_acc:.4f} ± {std_acc:.4f}")
#     print(f"🏆 Gene {gene} 测试AUC = {mean_auc:.4f} ± {std_auc:.4f}")
#     print(f"🏆 Gene {gene} 测试AUPR = {mean_ap:.4f} ± {std_ap:.4f}")
#
#     results.append({
#         "gene": gene,
#         "acc_mean": mean_acc, "acc_std": std_acc,
#         "auc_mean": mean_auc, "auc_std": std_auc,
#         "ap_mean": mean_ap, "ap_std": std_ap
#     })
#
# # === 保存结果 ===
# pd.DataFrame(results).to_csv("gene_test_summary.csv", index=False)
# print("✅ 所有结果已保存至 gene_test_summary.csv")