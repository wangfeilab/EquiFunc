# step1:
# this script is used for preprocessing the raw pretraining dataset, to only retain effective ATOM lines in each pdb
#清除pdb文件中多余信息
import os
import pickle


def cleaning_pdb(root_path, folder_name):

    pdbs = sorted(os.listdir(root_path + folder_name))

    new_path = root_path + folder_name.strip('/') + '_cleaned/'
    if not os.path.exists(new_path):
        os.makedirs(new_path)

    residues = ['ARG', 'MET', 'VAL', 'ASN', 'PRO', 'THR', 'PHE', 'ASP', 'ILE', \
                'ALA', 'GLY', 'GLU', 'LEU', 'SER', 'LYS', 'TYR', 'CYS', 'HIS', 'GLN', 'TRP']
    residue_set = set(residues)
    residue_get = set()
    aa_outlier = dict()

    counter1 = 0
    for pdb in pdbs:
        counter1 += 1
        if counter1 % 1000 == 0:
            print('counter1:', counter1)

        if os.path.exists(new_path + pdb): # the cleaned pdbs have existed in new_path
            continue
        else:
            with open(root_path + folder_name + '/' + pdb) as f:
                entry = f.readlines()

            # sometimes a protein chain will interact with non-residue chain and form a complex
            # in this case, we only consider residue based chains
            screened_list = []
            counter2 = 0
            last = '0' * 20
            for i in entry:
                counter2 += 1
                resname = i[17:20].strip()

                # 18-20, 3-digit name: residue name
                # Chimera allows (nonstandard) use of four-character residue names occupying an additional column to the right (extended to 21, but 18-20 should be canonical).
                if i[0:4] == 'ATOM' and len(resname) == 3: # remove non-residue atoms
                    screened_list.append(i)
                    residue_get.add(resname)
                    if resname not in residue_set:
                        if pdb[:-4] not in aa_outlier.keys():
                            aa_outlier[pdb[:-4]] = []
                            aa_outlier[pdb[:-4]].append(resname)
                        else:
                            aa_outlier[pdb[:-4]].append(resname)
                # a check about non-residue atoms
                elif i[0:4] == 'ATOM' and len(resname) != 3:
                    print('non-residue atoms:', pdb[:-4], i)
                # foldx TER: 4-digit, pymol TER: other_Mut-digit, pretraining dataset: 81-dight (https://www.cgl.ucsf.edu/chimera/docs/UsersGuide/tutorials/pdbintro.html), here we unify this to 4-digit
                # raw TER: TER    1192      THR A  63
                elif i[0:3] == 'TER': # the last 'TER' will be removed after foldx
                    screened_list.append(i[0:3] + '\n')

                # for recording the last line in current pdb
                # last = i

            # currently do not change atom serial numbers and residue serial numbers
            temp_file = open(new_path + pdb, 'w')
            for i in screened_list:
                temp_file.writelines(i)
            temp_file.close()

    # store the amino acid type information for each set
    print('20 common residue set:', residue_set)
    print('residue types gotten from current dataset:', residue_get)
    with open(root_path + '{}_residue_set.pkl'.format(folder_name.strip('/')), 'wb') as f:
        pickle.dump({'residue_get':residue_get, 'aa_outlier': aa_outlier}, f)
    with open(root_path + '{}_residue_set.pkl'.format(folder_name.strip('/')), 'rb') as f:
        data = pickle.load(f)
    print('{}_residue_set.pkl:'.format(folder_name.strip('/')), data)


if __name__ == '__main__':
    root_path = 'NaCa/'  # data source folder path

    folder_name1= 'mutant'
    # folder_name2 = 'MT'

    cleaning_pdb(root_path, folder_name1)
    # cleaning_pdb(root_path, folder_name2)


# import os
# import pickle
# import concurrent.futures
#
# def process_pdb_file(root_path, folder_name, pdb, new_path, residue_set, residue_get, aa_outlier):
#     """ 处理单个 PDB 文件，筛选有效的 ATOM 行 """
#     cleaned_pdb_path = os.path.join(new_path, pdb)
#     if os.path.exists(cleaned_pdb_path):  # 已处理过的文件跳过
#         return
#
#     try:
#         with open(os.path.join(root_path, folder_name, pdb), 'r') as f:
#             entry = f.readlines()
#     except Exception as e:
#         print(f"Error reading {pdb}: {e}")
#         return
#
#     screened_list = []
#     for line in entry:
#         resname = line[17:20].strip()
#
#         if line.startswith("ATOM") and len(resname) == 3:
#             screened_list.append(line)
#             residue_get.add(resname)
#             if resname not in residue_set:
#                 aa_outlier.setdefault(pdb[:-4], []).append(resname)
#         elif line.startswith("ATOM") and len(resname) != 3:
#             print(f"non-residue atoms: {pdb[:-4]}, {line}")
#         elif line.startswith("TER"):
#             screened_list.append(line[:3] + '\n')
#
#     with open(cleaned_pdb_path, 'w') as temp_file:
#         temp_file.writelines(screened_list)
#
# def cleaning_pdb(root_path, folder_name, pdb_type):
#     """ 处理整个 PDB 文件夹 """
#     pdbs = sorted(os.listdir(os.path.join(root_path, folder_name)))
#
#     new_path = os.path.join(root_path, f"{folder_name}_{pdb_type}_cleaned")
#     os.makedirs(new_path, exist_ok=True)
#
#     residues = {'ARG', 'MET', 'VAL', 'ASN', 'PRO', 'THR', 'PHE', 'ASP', 'ILE',
#                 'ALA', 'GLY', 'GLU', 'LEU', 'SER', 'LYS', 'TYR', 'CYS', 'HIS', 'GLN', 'TRP'}
#     residue_get = set()
#     aa_outlier = {}
#
#     with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
#         futures = [
#             executor.submit(process_pdb_file, root_path, folder_name, pdb, new_path, residues, residue_get, aa_outlier)
#             for pdb in pdbs
#         ]
#         for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
#             if i % 1000 == 0:
#                 print(f'Processed {i} PDB files...')
#
#     # 存储残基信息
#     residue_info = {'residue_get': residue_get, 'aa_outlier': aa_outlier}
#     pkl_path = os.path.join(root_path, f"{folder_name}_residue_{pdb_type}.pkl")
#     with open(pkl_path, 'wb') as f:
#         pickle.dump(residue_info, f)
#
#     print(f"20 common residue set: {residues}")
#     print(f"residue types gotten from {pdb_type} dataset: {residue_get}")
#     print(f"Saved residue information to {pkl_path}")
#
# if __name__ == '__main__':
#     input_paths = {"WT": "WT", "WT_pfb_file": "WT_pfb_file"}
#     root_path = 'C:/Users/LENOVO/Desktop/DeepLearning/GVP/Test_protein_data/data/'
#
#     for pdb_type, folder in input_paths.items():
#         folder_name = os.path.join(root_path, folder)
#         if not os.path.exists(folder_name):
#             print(f"Warning: {folder} does not exist. Skipping...")
#             continue
#
#         print(f"Processing {pdb_type} files in {folder}...")
#         cleaning_pdb(root_path, folder, pdb_type)


