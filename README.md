# EquiFunc

Official code for the paper **"EquiFunc: predicting missense mutation effects by integrating geometric neural networks and pre-trained models"** (*Bioinformatics*, 2026).

EquiFunc predicts the functional effects of missense mutations by jointly modeling wild-type (WT) and mutant protein structures. It builds graph representations from 3D coordinates with a **multi-relational equivariant geometric neural network (GVP-GNN)**, integrates **ProtTrans** pretrained sequence embeddings, and performs binary classification of mutations as **gain-of-function (GOF)** or **loss-of-function (LOF)**.

## Overview

The pipeline consists of four stages: data preprocessing, feature construction, model training, and independent testing.

```
Raw PDB structures (WT / Mutant)
        │
        ├─ ① _1_run_cleaning_pdb.py         Clean PDB files (keep valid ATOM / TER lines only)
        ├─ ① _1_run_foldx_wild_repair.py    Repair WT structures with FoldX RepairPDB
        ├─ ② _2_run_completing_sidechain.py Complete side-chain atoms with FoldX BuildModel
        │
        ├─ ③ _3_generate_json_input.py      Parse PDBs → paired WT/MT JSONL
        ├─ ③ _3_run_prottrans_features.py   Per-residue ProtT5-XL-U50 sequence features
        ├─ ③ _3_generate_residuefeats.py    Build PyG graphs (node/edge features, dual-graph)
        │
        ├─ ④ _4_run_adenoising_rgraph.py    5-fold cross-validation training
        └─ ⑤ _5_run_evaluation.py           Evaluation on the independent test set
```

## Requirements

- Python ≥ 3.9 (developed with 3.9 / 3.12)
- PyTorch (CUDA version; training and evaluation scripts use GPU by default)
- torch-geometric, torch-cluster
- transformers (for loading ProtT5-XL-U50)
- scikit-learn, imbalanced-learn
- pandas, numpy, matplotlib, tqdm, openpyxl

```bash
pip install torch torch-geometric torch-cluster transformers scikit-learn imbalanced-learn pandas numpy matplotlib tqdm openpyxl
```

## Citation

If this code is helpful to your research, please cite our paper:

```bibtex
@article{euqifunc2026,
  title   = {EquiFunc: predicting missense mutation effects by integrating geometric neural networks and pre-trained models},
  author  = {Wang, Fei and Zhang, Jinbo and Pang, Kaifang and Li, Xiaoyan and Chen, Hai and Lei, Xiujuan and Wu, Fang-Xiang and Su, Yansen and Zheng, Chunhou and Xia, Junfeng},
  journal = {Bioinformatics},
  year    = {2026},
}
```
