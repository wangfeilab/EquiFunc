import os
import torch
import numpy as np
import re
from transformers import T5Tokenizer, T5EncoderModel
from tqdm import tqdm
import datetime
import gc
import warnings

warnings.filterwarnings("ignore")

def get_prottrans_features(fasta_file, output_path, model_path="./Prot-T5-XL-U50", gpu="0"):
    os.environ["OMP_NUM_THREADS"] = "1"

    ID_list = []
    seq_list = []
    with open(fasta_file, "r") as f:
        lines = f.readlines()
    for line in lines:
        line = line.strip()
        if line.startswith(">"):
            ID_list.append(line[1:])
        elif line:
            seq_list.append(" ".join(list(line)))  # 加空格是为 ProtT5 所需格式

    print("加载模型中...")
    tokenizer = T5Tokenizer.from_pretrained(model_path, do_lower_case=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(model_path, local_files_only=True)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    gc.collect()

    print("模型加载完毕，开始生成特征")
    starttime = datetime.datetime.now()
    batch_size = 1

    for i in tqdm(range(0, len(ID_list), batch_size)):
        batch_IDs = ID_list[i:i + batch_size]
        batch_seqs = [re.sub(r"[UZOB]", "X", seq) for seq in seq_list[i:i + batch_size]]

        tokens = tokenizer.batch_encode_plus(batch_seqs, add_special_tokens=True, padding=True)
        input_ids = torch.tensor(tokens["input_ids"]).to(device)
        attention_mask = torch.tensor(tokens["attention_mask"]).to(device)

        with torch.no_grad():
            embeddings = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.cpu().numpy()

        for j, seq_id in enumerate(batch_IDs):
            seq_len = (attention_mask[j] == 1).sum()
            seq_embedding = embeddings[j][:seq_len - 1]  # 去除终止符
            print(f"{seq_id}: 原始特征 shape = {seq_embedding.shape}")

            # 直接保存原始特征
            np.save(os.path.join(output_path, seq_id + ".npy"), seq_embedding)

    print("全部序列处理完毕，用时：", datetime.datetime.now() - starttime)

if __name__ == "__main__":
    fasta_file = "/data1/zhangjinbo/project/protrans/new_mutant_sequences.fasta"
    output_path = "/data1/zhangjinbo/project/protrans/new_mutant_sequences/"
    model_path = "/data1/zhangjinbo/project/protrans/Prot-T5-XL-U50"
    gpu = "0"

    os.makedirs(output_path, exist_ok=True)
    get_prottrans_features(fasta_file, output_path, model_path, gpu)
