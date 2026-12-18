# step3:
# after completing side chain atoms for each dataset
# next we need to call relevant function to generate input for pytorch Dataset, to get gvp input for each sample (_3_generate_residuefeats)
import os
import json
import pandas as pd
import numpy as np


def main_chain_processing(coords_folder_path,  pdb):
    # 如果没有扩展名，添加 ".pdb" 扩展名
    if not pdb.endswith('.pdb'):
        pdb += '.pdb'

    num_chains = 0
    sidechain_dict = dict()
    # sasa_dict = dict()  # storing sasa related information based on cr_token format
    chain_set = set()
    name = pdb[:-4]

    N_list = []
    CA_list = []
    C_list = []
    O_list = []
    AA_list = []  # residue type list
    res_idx_list = []  # effective residue sequence identifiers (based on cr_token, excluding non-natural AAs), for retrieving side chain atoms sequentially
    complete_res_idx_list = [] # complete residue sequence identifiers

    residues = ['ARG', 'MET', 'VAL', 'ASN', 'PRO', 'THR', 'PHE', 'ASP', 'ILE',
                'ALA', 'GLY', 'GLU', 'LEU', 'SER', 'LYS', 'TYR', 'CYS', 'HIS', 'GLN', 'TRP']
    res_code = ['R', 'M', 'V', 'N', 'P', 'T', 'F', 'D', 'I',
                'A', 'G', 'E', 'L', 'S', 'K', 'Y', 'C', 'H', 'Q', 'W']
    res2code = {x: idxx for x, idxx in zip(residues, res_code)}
    backbone_atom = ['C', 'CA', 'N', 'O']

    # use pdb name to read the pdb file and corresponding sasa file simultaneously
    with open(coords_folder_path + pdb) as f:
        lines = f.readlines()
    # with open(sasa_folder_path + pdb + '.sasa') as f:
    #     sasa_lines = f.readlines()

    def get_coords(line):
        if len(line[30:38].strip()) != 0:
            x = float(line[30:38].strip())
        else:
            x = float('nan')  # nan in math format
        if len(line[38:46].strip()) != 0:
            y = float(line[38:46].strip())
        else:
            y = float('nan')
        if len(line[46:54].strip()) != 0:
            z = float(line[46:54].strip())
        else:
            z = float('nan')
        return x, y, z

    residue_flag, residue_flag_ = -1, -1
    for line in lines:

        if line[0:4] == 'ATOM':
            resname = line[16:21].strip()  # residue name
            chainid = line[21] # chain id
            res_idx = line[22:28].strip()  # current residue idx, can solve the case of "H_100A", "H_100B", and "H_100C"
            cr_token = '{}_{}'.format(chainid, res_idx)
            if residue_flag_ != cr_token: # record the complete AA sequence
                complete_res_idx_list.append(cr_token)
                residue_flag_ = cr_token
            if residue_flag != cr_token: # enter a new residue, record the effective AA sequence
                if resname[-3:] in residues: # in the case of 4-digit residue name
                    res_idx_list.append(cr_token)
                    AA_list.append(res2code[resname])
                    residue_flag = cr_token
                else:
                    print('non-natural residue line in {}:'.format(name), line) # allow to print
                    continue # skip current non-natural line for detection

        elif line[0:3] == 'TER':
            AA_list.append(':')

            num_chains += 1

        if line[0:4] == 'ATOM':
            atomname = line[12:16].strip()
            chainid = line[21]
            res_idx = line[22:28].strip()  # get residue idx in current line (only atom line consider res_idx)
            cr_token = '{}_{}'.format(chainid, res_idx)
            # about retrieving backbone coordinates
            if atomname == 'N':
                N_x, N_y, N_z = get_coords(line)  # need the complete line as input
                N_list.append([N_x, N_y, N_z])
            elif atomname == 'CA':
                CA_x, CA_y, CA_z = get_coords(line)
                CA_list.append([CA_x, CA_y, CA_z])
            elif atomname == 'C':
                C_x, C_y, C_z = get_coords(line)
                C_list.append([C_x, C_y, C_z])
            elif atomname == 'O':
                O_x, O_y, O_z = get_coords(line)
                O_list.append([O_x, O_y, O_z])


            elif (atomname not in set(backbone_atom)) and (not atomname.startswith(('H'))):
                sc_x, sc_y, sc_z = get_coords(line)
                if cr_token not in sidechain_dict.keys():  # every cr_token represents an individual residue in current protein
                    sidechain_dict[cr_token] = []
                    sidechain_dict[cr_token].append([atomname, sc_x, sc_y, sc_z])
                else:
                    sidechain_dict[cr_token].append([atomname, sc_x, sc_y, sc_z])


    if line[0:3] != 'TER': # until this step, only 'ATOM' and 'TER' will be retained in the pdb (foldx format, the last 'TER' will not be retained)
        num_chains += 1

    # sort the atom set in each side chain (for the consistency between WT and WT_pfb_file)
    for key in sidechain_dict.keys():
        sidechain_dict[key] = sorted(sidechain_dict[key])


    assert len(N_list) == len(CA_list) == len(C_list) == len(O_list), 'The length of coordinate lists is different for backbone atoms in {}'.format(pdb)
    seq = ''.join(AA_list)
    coords = {'N': N_list, 'CA': CA_list, 'C': C_list, 'O': O_list}



    # if len(sasa_lines)-1 != len(res_idx_list): # *** current logic for SASA generation is based on effective natural AAs (also ignoring non-natural AAs) ***
    #
    #     print('repeated cr_token protein name:', pdb, 'sasa_lines:', len(sasa_lines)-1, 'res_idx_list:', len(res_idx_list), len(res_idx_list) % (len(sasa_lines)-1))
    #
    #     with open('Test_protein_data/data_information/{}_repeated_cr_token_protein.txt'.format(coords_folder_path.split('/')[-2]), 'a') as f:
    #         f.write(
    #             'repeated cr_token protein name: {}'.format(pdb) + 'sasa_lines: {}'.format(len(sasa_lines)-1) + 'res_idx_list: {}, {}'.format(len(res_idx_list), len(res_idx_list) % (len(sasa_lines)-1)) + '\n')
    #     return 0
    #
    # counter2 = 0
    #
    # assert len(sasa_lines)-1 == len(res_idx_list), 'cr token number should be the same in the SASA file and corresponding effective coordinate file for {}'.format(name)
    #
    # for sasaline, check in zip(sasa_lines, ['start'] + res_idx_list):
    #
    #     counter2 += 1
    #     if counter2 == 1:  # removing the title line
    #         continue
    #
    #
    #     res_idx = sasaline.split()[0] # get the residue serial number provided in SASA file (res_idx)
    #     res_check = check.split('_')[-1] # get the residue serial number provided in coordinate file (check_), check: L_1B, check_: 1B, res_idx: 1
    #
    #     s = ''.join([i for i in res_idx if not i.isalpha()])
    #     v = ''.join([i for i in res_check if not i.isalpha()])
    #
    #     assert s == v, 'current residue serial number in SASA: {}, in coords: {} (in {})'.format(res_idx, res_check, pdb)
    #     if res_check != res_idx:
    #         res_idx = res_check # subject to the serial number in coordinate file
    #
    #
    #     if check in res_idx_list:
    #         chainid = sasaline.split()[1]
    #         asa_complex = sasaline.split()[2]
    #         asa_single = sasaline.split()[3]
    #         dasa = sasaline.split()[4]
    #         interface = sasaline.split()[5]
    #
    #         sasa_dict['{}_{}'.format(chainid, res_idx)] = {'asa_complex': asa_complex, 'asa_single': asa_single, 'dasa': dasa, 'interface': interface}
    #     else:
    #         print('current cr_token is in non-natural amino acid:', name, check)

    return {'seq': seq, 'coords': coords, 'num_chains': num_chains, 'name': name,
            'sidechain_dict': sidechain_dict, 'res_idx_list': res_idx_list, 'len_complete_aalist': len(complete_res_idx_list), 'len_effective_aalist': len(res_idx_list)}


def generate_mutation_pairs(root_path, coords_folder_path_wt, coords_folder_path_mt, csv_path):
    """ 从CSV文件生成野生型-突变型配对的JSON数据 """
    print(f"Generating mutation pairs from {csv_path}")

    # 读取CSV文件
    df = pd.read_csv(csv_path)
    pairs = []

    # 遍历CSV文件中的每一行
    for _, row in df.iterrows():
        wt_pdb = row['wild']
        mt_pdb = row['mutant']
        label = row['label']  # 假设CSV文件中有一列名为'label'，用于分类任务

        # 处理野生型 PDB 文件
        wt_data = main_chain_processing(
            os.path.join(root_path, coords_folder_path_wt),
            wt_pdb
        )

        # 处理突变型 PDB 文件
        mt_data = main_chain_processing(
            os.path.join(root_path, coords_folder_path_mt),
            mt_pdb
        )

        # 如果数据存在，则生成配对
        if wt_data and mt_data:
            pair = {
                "wild": wt_data,
                "mutant": mt_data,
                "label": label
            }
            pairs.append(pair)

    # 将结果保存为 JSONL 文件
    save_path = os.path.join(root_path, 'foldx_mutation_pairs.jsonl')
    with open(save_path, 'w') as f:
        for pair in pairs:
            f.write(json.dumps(pair) + '\n')

    print(f"Successfully generated {len(pairs)} mutation pairs and saved to {save_path}")


def sidec_checker(pdb_name, wt_sidec, mt_sidec, mutation):
    """ 校验并调整野生型和突变型的侧链数据 """
    wt_keys = set(wt_sidec.keys())
    common_keys = sorted(list(wt_keys))

    # 处理突变信息，将 residue serial numbers 转换为大写
    mutation = ['{}_{}'.format(entry.split(':')[0], entry.split(':')[-1][1:-1].upper()) for entry in
                mutation.split(',')]
    common_keys = [key for key in common_keys if key not in mutation]

    for key in common_keys:
        # 获取野生型和突变型的侧链原子名字集合
        wt_sidec_names = set(np.array(wt_sidec[key])[:, 0])
        mt_sidec_names = set(np.array(mt_sidec[key])[:, 0])

        # 如果名字集合不一致，调整突变型的数据
        if wt_sidec_names != mt_sidec_names:
            print(f"Difference in side chain atoms between WT and MT in {pdb_name}: {key}")
            screened_mt_sidec = []
            for atom in mt_sidec[key]:
                if atom[0] in wt_sidec_names:
                    screened_mt_sidec.append(atom)
            mt_sidec[key] = screened_mt_sidec
            assert wt_sidec_names == set(np.array(mt_sidec[key])[:,
                                         0]), f"{set(np.array(wt_sidec[key])[:, 0])} | {set(np.array(mt_sidec[key])[:, 0])}"

    return wt_sidec, mt_sidec


# 主程序入口
if __name__ == '__main__':
    root_path = 'D:\\deeplearning\\GVP\\tesedata老蛋白新突变\\'
    coords_folder_path_wt = 'wt_pdbs_new-oldpro/'  # 存放野生型PDB文件的文件夹
    # sasa_folder_path_wt = 'WT_cleaned_foldx_sasa/'  # 存放野生型SASA文件的文件夹
    coords_folder_path_mt = 'final_formattedoldpro/'  # 存放突变型PDB文件的文件夹
    # sasa_folder_path_mt = 'MT_cleaned_foldx_sasa/'  # 存放突变型SASA文件的文件夹
    csv_path = 'D:\\deeplearning\\GVP\\tesedata老蛋白新突变\\old_new.csv'  # 包含野生型-突变型配对信息及分类标签的CSV文件路径


    # root_path = 'C:/Users/LENOVO/Desktop/deeplearning/GVP/700/700/'
    # coords_folder_path_wt = 'WT_cleaned_foldx/'  # 存放野生型PDB文件的文件夹
    # # sasa_folder_path_wt = 'WT_cleaned_foldx_sasa/'  # 存放野生型SASA文件的文件夹
    # coords_folder_path_mt = 'MT_cleaned_foldx/'  # 存放突变型PDB文件的文件夹
    # # sasa_folder_path_mt = 'MT_cleaned_foldx_sasa/'  # 存放突变型SASA文件的文件夹
    # csv_path = '700/700_test_dataset.csv'  # 包含野生型-突变型配对信息及分类标签的CSV文件路径

    # root_path = 'C:/Users/LENOVO/Desktop/deeplearning/GVP/单个基因蛋白质测试/外部/KRAS/'
    # coords_folder_path_wt = 'wild/'  # 存放野生型PDB文件的文件夹
    # # sasa_folder_path_wt = 'WT_cleaned_foldx_sasa/'  # 存放野生型SASA文件的文件夹
    # coords_folder_path_mt = 'mutant/'  # 存放突变型PDB文件的文件夹
    # # sasa_folder_path_mt = 'MT_cleaned_foldx_sasa/'  # 存放突变型SASA文件的文件夹
    # csv_path = '单个基因蛋白质测试/外部/KRAS/KRAS.csv'  # 包含野生型-突变型配对信息及分类标签的CSV文件路径

    generate_mutation_pairs(
        root_path,
        coords_folder_path_wt,
        # sasa_folder_path_wt,
        coords_folder_path_mt,
        # sasa_folder_path_mt,
        csv_path
    )



# import os
# import json
# import pandas as pd
# import numpy as np
#
#
# def main_chain_processing(pdb_path, pdb_name):
#     if not pdb_path.endswith(".pdb"):
#         pdb_path += ".pdb"
#
#     if not os.path.exists(pdb_path):
#         print(f"[Warning] File not found: {pdb_path}")
#         return None
#
#     N_list, CA_list, C_list, O_list = [], [], [], []
#     AA_list, res_idx_list, complete_res_idx_list = [], [], []
#     sidechain_dict = {}
#     num_chains = 0
#     chain_set = set()
#     backbone_atom = ['C', 'CA', 'N', 'O']
#
#     residues = ['ARG', 'MET', 'VAL', 'ASN', 'PRO', 'THR', 'PHE', 'ASP', 'ILE',
#                 'ALA', 'GLY', 'GLU', 'LEU', 'SER', 'LYS', 'TYR', 'CYS', 'HIS', 'GLN', 'TRP']
#     res_code = ['R', 'M', 'V', 'N', 'P', 'T', 'F', 'D', 'I',
#                 'A', 'G', 'E', 'L', 'S', 'K', 'Y', 'C', 'H', 'Q', 'W']
#     res2code = {x: idxx for x, idxx in zip(residues, res_code)}
#
#     def get_coords(line):
#         x = float(line[30:38].strip() or 'nan')
#         y = float(line[38:46].strip() or 'nan')
#         z = float(line[46:54].strip() or 'nan')
#         return x, y, z
#
#     with open(pdb_path, 'r') as f:
#         lines = f.readlines()
#
#     residue_data = {}
#     residue_flag = ''
#     for line in lines:
#         if not line.startswith('ATOM'):
#             continue
#
#         atomname = line[12:16].strip()
#         resname = line[17:20].strip()
#         chainid = line[21]
#         res_idx = line[22:28].strip()
#         cr_token = f"{chainid}_{res_idx}"
#
#         if cr_token not in residue_data:
#             residue_data[cr_token] = {
#                 'resname': resname,
#                 'atoms': {}
#             }
#             complete_res_idx_list.append(cr_token)
#
#         coords = get_coords(line)
#         residue_data[cr_token]['atoms'][atomname] = coords
#
#         # 侧链原子
#         if atomname not in backbone_atom and not atomname.startswith('H'):
#             if cr_token not in sidechain_dict:
#                 sidechain_dict[cr_token] = []
#             sidechain_dict[cr_token].append([atomname, *coords])
#
#     # 过滤有效残基（主链原子齐全）
#     for cr_token in residue_data:
#         atoms = residue_data[cr_token]['atoms']
#         resname = residue_data[cr_token]['resname']
#
#         if resname not in res2code:
#             print(f"[Skip] Non-natural residue in {pdb_name}: {cr_token} ({resname})")
#             continue
#
#         if not all(atom in atoms for atom in backbone_atom):
#             print(f"[Skip] Missing backbone atoms in {pdb_name}: {cr_token}")
#             continue
#
#         res_idx_list.append(cr_token)
#         AA_list.append(res2code[resname])
#         N_list.append(list(atoms['N']))
#         CA_list.append(list(atoms['CA']))
#         C_list.append(list(atoms['C']))
#         O_list.append(list(atoms['O']))
#
#     # 排序侧链原子
#     for key in sidechain_dict:
#         sidechain_dict[key] = sorted(sidechain_dict[key])
#
#     seq = ''.join(AA_list)
#     coords = {'N': N_list, 'CA': CA_list, 'C': C_list, 'O': O_list}
#
#     return {
#         'seq': seq,
#         'coords': coords,
#         'num_chains': 1,  # 简化处理
#         'name': pdb_name,
#         'sidechain_dict': sidechain_dict,
#         'res_idx_list': res_idx_list,
#         'len_complete_aalist': len(complete_res_idx_list),
#         'len_effective_aalist': len(res_idx_list)
#     }
#
#
# def generate_mutation_pairs(root_path, wt_dir, mt_dir, csv_path):
#     print(f"Generating mutation pairs from {csv_path}")
#     df = pd.read_csv(os.path.join(root_path, csv_path))
#     pairs = []
#
#     for _, row in df.iterrows():
#         wt_name = row['wild'].replace(".pdb", "")
#         mt_name = row['mutant'].replace(".pdb", "")
#         label = row['label']
#
#         wt_path = os.path.join(root_path, wt_dir, wt_name + ".pdb")
#         mt_path = os.path.join(root_path, mt_dir, mt_name + ".pdb")
#
#         wt_data = main_chain_processing(wt_path, wt_name)
#         mt_data = main_chain_processing(mt_path, mt_name)
#
#         if wt_data is None or mt_data is None:
#             print(f"[Skip] Missing data for {wt_name} or {mt_name}")
#             continue
#
#         pairs.append({
#             "wild": wt_data,
#             "mutant": mt_data,
#             "label": label
#         })
#
#     save_path = os.path.join(root_path, 'mutation_pairs.jsonl')
#     with open(save_path, 'w') as f:
#         for pair in pairs:
#             f.write(json.dumps(pair) + '\n')
#
#     print(f"✅ Saved {len(pairs)} mutation pairs to {save_path}")
#
#
# if __name__ == '__main__':
#     root_path = 'C:/Users/LENOVO/Desktop/deeplearning/GVP/Test_protein_data/data/'
#     coords_folder_path_wt = 'WT_cleaned_foldx/'
#     coords_folder_path_mt = 'MT_cleaned_foldx/'
#     csv_path = 'test_mut_dataset_with_supplement_484.csv'
#
#     generate_mutation_pairs(
#         root_path,
#         coords_folder_path_wt,
#         coords_folder_path_mt,
#         csv_path
#     )
