# step3:
# based on pdbs with completed side chains, generate pytorch DataLoader for pretraining
import json
import numpy as np
import tqdm, random
import torch, math
import torch.utils.data as data
import torch.nn.functional as F
import torch_geometric
import torch_cluster
import copy
import tqdm
import re


class BatchSampler(data.Sampler):

    def __init__(self, node_counts, max_nodes=3000, shuffle=True):

        self.node_counts = node_counts
        # [330, 129, 185, 415, 366], a group of values indicating residue number of each protein
        self.idx = [i for i in range(len(node_counts)) if node_counts[i] <= max_nodes]
        self.shuffle = shuffle
        self.max_nodes = max_nodes
        self._form_batches()

    def _form_batches(self):
        self.batches = []
        if self.shuffle: random.shuffle(self.idx)
        idx = self.idx
        # iterate all idx satisfying the max_nodes limitation
        while idx:
            batch = []
            n_nodes = 0
            while idx and n_nodes + self.node_counts[idx[0]] <= self.max_nodes:
                next_idx, idx = idx[0], idx[1:]
                n_nodes += self.node_counts[next_idx]
                batch.append(next_idx)

            self.batches.append(batch)

    def __len__(self):
        if not self.batches: self._form_batches()
        return len(self.batches)

    def __iter__(self):
        if not self.batches: self._form_batches()
        for batch in self.batches: yield batch  # used in generator for iteration


class PretrainingDataset:
    def __init__(self, path, splits_path):
        with open(splits_path) as f:
            dataset_splits = json.load(f)

        train_list, val_list = dataset_splits['train'], dataset_splits['val']
        self.train, self.val = [], []

        with open(path) as f:
            lines = f.readlines() # each entry in lines is a json txt file waiting to be transformed into python dict

        for line in tqdm.tqdm(lines):
            entry = json.loads(line)

            name = entry['name']
            coords = entry['coords']
            entry['coords'] = list(zip(coords['N'], coords['CA'], coords['C'], coords['O']))
            if name in train_list:
                self.train.append(entry)
            elif name in val_list:
                self.val.append(entry)


class PretrainingGraphDataset(data.Dataset):
    def __init__(self, data_list, noise_type: str, noise: float = 1.0, mask_prob: float = 0.15, only_CA = True, if_sidec_noise = True, SASA_mask = False, num_positional_embeddings=16, top_k = 20, num_rbf=16, device='cpu',##top_k = 30
                 sidec_chain_normalization = False, whether_AA_prediction = False, whether_spatial_graph = True, whether_sidec_prediction = False, whether_CG_feature = False, CG_encoding_type='sincos', CG_mask = False,esm2_output_path=None,
                 dssp_output_path=None,prottrans_output_path=None):
        super(PretrainingGraphDataset, self).__init__()

        self.output_prottrans = prottrans_output_path # Store output path for ProtTrans features
        # self.output_esm2 = esm2_output_path  # Store output path for ESM2 features
        # self.output_dssp = dssp_output_path  # Store output path for DSSP features

        self.data_list = data_list # training/val list that stores each entry in the format of dict
        self.top_k = top_k
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.device = device
        self.node_counts = [len(''.join(e['seq'].split(':'))) for e in data_list] # used for passing residue node number to PyG DataLoader

        self.letter_to_num = {'C': 4, 'D': 3, 'S': 15, 'Q': 5, 'K': 11, 'I': 9,
                       'P': 14, 'T': 16, 'F': 13, 'A': 0, 'G': 7, 'H': 8,
                       'E': 6, 'L': 10, 'R': 1, 'W': 17, 'V': 19,
                       'N': 2, 'Y': 18, 'M': 12}
        self.num_to_letter = {v:k for k, v in self.letter_to_num.items()}
        self.atom_mass = {'C': 0.1621, 'N': 0.1891, 'O': 0.2160, 'S': 0.4328}
        # temp = 12.011 + 14.0067 + 15.9994 + 32.06
        # print(12.011/temp, 14.0067/temp, 15.9994/temp, 32.06/temp)

        self.whether_sidec_prediction = whether_sidec_prediction
        self.sidec_chain_normalization = sidec_chain_normalization  # for further normalization of side chain coordinates
        self.whether_AA_prediction = whether_AA_prediction # for adding an extra AA prediction task
        self.whether_spatial_graph = whether_spatial_graph
        self.whether_CG_feature = whether_CG_feature # indicating whether to use CG features
        self.CG_encoding_type = CG_encoding_type  # 'sin'/'onehot'/None

        self.noise_type = noise_type
        self.noise = noise # noise is used to control the magnitude of generated noise (similar to control the variance on the top of the standard normal distribution)
        self.mask_prob = mask_prob
        self.only_CA = only_CA # only perturb coordinates of CA in backbone (while the protein centroid is calculated based on C/CA/N/O in backbone), else disturb the whole backbone
        self.if_sidec_noise = if_sidec_noise # whether add noise to side chain atoms
        self.CG_mask = CG_mask # for determining whether to use CG as an auxiliary prediction task (given self.whether_CG_feature = True)
        self.counter = 0

        if self.noise_type == 'trunc_normal': # draw from normal distribution with truncated value
            self.noise_f = lambda num_mask: np.clip(
                np.random.randn(num_mask, 4, 3) * self.noise, a_min=-self.noise * 2.0, a_max=self.noise * 2.0) # in original version of uni-mol, the generated noise is [num_mask, 3] shape, currently is [num_mask, 4, 3] shape
        elif self.noise_type == 'normal':
            self.noise_f = lambda num_mask: np.random.randn(num_mask, 4, 3) * self.noise
        elif self.noise_type == 'uniform':
            self.noise_f = lambda num_mask: np.random.uniform(
                low=-self.noise, high=self.noise, size=(num_mask, 4, 3))
        else:
            self.noise_f = lambda num_mask: np.zeros((max(1, num_mask), 4, 3))[:num_mask]###

        if self.if_sidec_noise == True: # currently generate a noise for side chain atom set of each residue
            if self.noise_type == 'trunc_normal':
                self.sidec_noise_f = lambda num_mask: np.clip(
                    np.random.randn(num_mask, 3) * self.noise, a_min=-self.noise * 2.0, a_max=self.noise * 2.0)
            elif self.noise_type == 'normal':
                self.sidec_noise_f = lambda num_mask: np.random.randn(num_mask, 3) * self.noise
            elif self.noise_type == 'uniform':
                self.sidec_noise_f = lambda num_mask: np.random.uniform(
                    low=-self.noise, high=self.noise, size=(num_mask, 3))
            else:
                self.sidec_noise_f = lambda num_mask: 0.0

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, i):
        return self._featurize_as_graph(self.data_list[i], i)

    def _featurize_as_graph(self, protein, i):
        name = protein['name']
        with torch.no_grad(): # close the gradiant trace
            seq = protein['seq']
            # sasa_dict = protein['sasa_dict']
            # according to current logic, we need to corrupt coordinates at first, and generate features based on corrupted coordinates
            original_coords = protein['coords']
            original_sidec = copy.deepcopy(protein['sidechain_dict'])

            residue_list = protein['res_idx_list']
            residue_num = len(residue_list) # protein['res_idx_list'] stores all residue identifier in current protein
            assert residue_num > 0, 'Residue number in current protein should be larger than 0: {}'.format(name)
            sidec_atom_list, atom_set = dict(), set()
            for res in residue_list:
                if res in original_sidec.keys():
                    atoms = [i[0] for i in np.array(original_sidec[res])[:, 0]]
                    sidec_atom_list[res] = torch.as_tensor([self.atom_mass[j] for j in atoms], device=self.device, dtype=torch.float32).view(-1, 1)
                    for atom in atoms:
                        atom_set.add(atom)
            for key in original_sidec.keys():
                original_sidec[key] = torch.as_tensor(np.array(original_sidec[key])[:, 1:].astype(np.float32), device=self.device, dtype=torch.float32)

            num_mask = int(self.mask_prob * residue_num + np.random.rand())
            mask_res = np.random.choice(residue_list, num_mask, replace=False).tolist() # replace=False: no duplicates, the order in mask_res is perturbed
            mask = np.isin(residue_list, mask_res) # a numpy mask determining whether elements in A occur in B (np.isin(A, B)), in the order of residue_list
            num_mask = mask.astype(np.int32).sum() # boolean to int, mask value = True/1 represents this residue will be corrupted

            # 2. start to process coordinates, all features generated will be based on new coordinates
            assert original_coords is not None, "Error: original_coords is None!"
            assert isinstance(original_coords,
                              (list, np.ndarray)), f"Error: original_coords type is {type(original_coords)}"
            assert len(original_coords) > 0, "Error: original_coords is empty!"###
            new_coords = np.copy(np.array(original_coords)) # (126, 4, 3)
            assert new_coords.ndim == 3, f"Error: new_coords shape is {new_coords.shape}, expected (N, 4, 3)"###
            if self.only_CA == True:
                temp_noise = self.noise_f(num_mask)[:, 1]
                new_coords[mask, 1] += temp_noise
            else:
                temp_noise = self.noise_f(num_mask)
                new_coords[mask, :] += temp_noise

            original_coords = torch.as_tensor(original_coords, device=self.device, dtype=torch.float32)
            new_coords = torch.as_tensor(new_coords, device=self.device, dtype=torch.float32)

            original_ca_label = original_coords[:, 1][mask] # atom order here: N, CA, C, O, based on absolute coordinates
            new_ca_label = new_coords[:, 1][mask]

            original_centroid = self.centroid(original_coords)
            new_centroid = self.centroid(new_coords)
            original_coords = original_coords - original_centroid
            new_coords = new_coords - new_centroid # this is the normalization of new backbone coordinates, next, we also need to normalize side chain atoms using the centroid

            mask_nan = torch.isfinite(new_coords.sum(dim=(1, 2)))
            assert (~mask_nan).sum() == 0, 'Current pdb has invalid coordinates.' # if new_coords has invalid coordinates, original_coords will have them as well
            original_X_ca = original_coords[:, 1] # based on normalized coordinates, to generate other relevant features
            new_X_ca = new_coords[:, 1]

            new_sidec = copy.deepcopy(original_sidec)
            for key in original_sidec.keys():
                original_sidec[key] = original_sidec[key] - original_centroid
            for key in new_sidec.keys(): # side chain coordinate normalization
                new_sidec[key] = new_sidec[key] - new_centroid

            if self.if_sidec_noise:
                sorted_mask_res = sorted(mask_res)
                assert num_mask == len(sorted_mask_res), 'relevant error pdb name: {}, num_mask: {}, len(sorted_mask_res): {}'.format(name, num_mask, len(sorted_mask_res))
                sidec_noise_f = torch.as_tensor(self.sidec_noise_f(num_mask), device=self.device, dtype=torch.float32)
                for i in range(num_mask):
                    if sorted_mask_res[i] in new_sidec.keys():
                        random_index = random.sample(range(new_sidec[sorted_mask_res[i]].size(0)), 1)
                        new_sidec[sorted_mask_res[i]][random_index] = new_sidec[sorted_mask_res[i]][random_index] + sidec_noise_f[i]

            new_edge_index = torch_cluster.knn_graph(new_X_ca, k=self.top_k) # knn_graph self loop default: False, the self-loop-like operation is realized in GVPConvLayer (formulas 4-5)
            new_pos_embeddings = self._positional_embeddings(new_edge_index)
            new_E_vectors = new_X_ca[new_edge_index[0]] - new_X_ca[new_edge_index[1]]
            new_rbf = _rbf(new_E_vectors.norm(dim=-1), D_count=self.num_rbf, device=self.device)
            if self.whether_spatial_graph:
                extra_edge_index = torch_cluster.radius_graph(new_X_ca, r=10.0)
                extra_pos_embeddings = self._positional_embeddings(extra_edge_index)
                extra_E_vectors = new_X_ca[extra_edge_index[0]] - new_X_ca[extra_edge_index[1]]
                extra_rbf = _rbf(extra_E_vectors.norm(dim=-1), D_count=self.num_rbf, device=self.device)

            new_dihedrals = self._dihedrals(new_coords)
            new_orientations = self._orientations(new_X_ca) # torch.Size([126, 2, 3])
            new_sidechains = self._sidechains(new_coords)
            aatype_onehot = F.one_hot(torch.LongTensor([self.letter_to_num[i] for i in seq if i!=':']), num_classes = 20).to(self.device)

            chainid_seq = []
            for i in range(len(seq.split(':'))):
                chainid_seq.extend([i] * len(seq.split(':')[i]))
            chainid_seq = torch.as_tensor(chainid_seq, device=self.device, dtype=torch.int32)/i # dividing i is for normalization
            # assert SASA.size() == interface.size() == chainid_seq.size(), 'SASA, interface, chainid_seq should have the same size in {}.'.format(name)
            if self.sidec_chain_normalization:
                length = torch.sqrt(torch.sum((new_coords.view(-1, 3) ** 2), -1))
                length = length[torch.argmax(length)]
                sidec_seq_max = (torch.concat([torch.max(new_sidec[i], dim=0, keepdim=True)[0] if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                    .type(torch.float32).to(self.device)
                sidec_seq_centroid = (torch.concat([torch.mean(new_sidec[i], dim=0, keepdim=True) if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                    .type(torch.float32).to(self.device)
                sidec_seq_mass = (torch.concat([torch.mean(new_sidec[i] * sidec_atom_list[i], dim=0, keepdim=True) if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                    .type(torch.float32).to(self.device)
                sidec_CA_relations = self._CA_to_sidechains(new_X_ca, new_sidec, residue_list)  # relative value, not influenced by the further normlization
                new_X_ca = new_X_ca / length
            else:
                sidec_seq_max = torch.concat([torch.max(new_sidec[i], dim=0, keepdim=True)[0] if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                    .type(torch.float32).to(self.device)
                sidec_seq_centroid = torch.concat([torch.mean(new_sidec[i], dim=0, keepdim=True) if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                    .type(torch.float32).to(self.device)
                sidec_seq_mass = torch.concat([torch.mean(new_sidec[i] * sidec_atom_list[i], dim=0, keepdim=True) if i in new_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                    .type(torch.float32).to(self.device) # also based on new_centroid
                # print(new_sidec['A_1'].size(), sidec_atom_list['A_1'].size(), sidec_seq_mass.size())
                sidec_CA_relations = self._CA_to_sidechains(new_X_ca, new_sidec, residue_list)

            assert aatype_onehot.size(0)  == new_dihedrals.size(0) == new_orientations.size(0) == new_sidechains.size(0) \
                   == sidec_seq_max.size(0) == sidec_seq_centroid.size(0) == sidec_seq_mass.size(0) == sidec_CA_relations.size(0) == chainid_seq.size(0) == new_X_ca.size(0), 'All generated features does not have the same length.'

            if self.whether_sidec_prediction == True:
                if self.sidec_chain_normalization:
                    length = torch.sqrt(torch.sum((original_coords.view(-1, 3) ** 2), -1))
                    length = length[torch.argmax(length)]
                    sidec_seq_max_label = (torch.concat([torch.max(original_sidec[i], dim=0, keepdim=True)[0] if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                        .type(torch.float32).to(self.device)[mask]
                    sidec_seq_centroid_label = (torch.concat([torch.mean(original_sidec[i], dim=0, keepdim=True) if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                        .type(torch.float32).to(self.device)[mask]
                    sidec_seq_mass_label = (torch.concat([torch.mean(original_sidec[i] * sidec_atom_list[i], dim=0, keepdim=True) if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) / length) \
                        .type(torch.float32).to(self.device)[mask]
                    sidec_CA_relations_label = self._CA_to_sidechains(original_X_ca, original_sidec, residue_list)[mask]  # relative value, not influenced by the further normlization
                else:
                    sidec_seq_max_label = torch.concat([torch.max(original_sidec[i], dim=0, keepdim=True)[0] if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                        .type(torch.float32).to(self.device)[mask]
                    sidec_seq_centroid_label = torch.concat([torch.mean(original_sidec[i], dim=0, keepdim=True) if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                        .type(torch.float32).to(self.device)[mask]
                    sidec_seq_mass_label = torch.concat([torch.mean(original_sidec[i] * sidec_atom_list[i], dim=0, keepdim=True) if i in original_sidec.keys() else torch.zeros(1, 3, device=self.device)
 for i in residue_list]) \
                        .type(torch.float32).to(self.device)[mask] # also based on new_centroid
                    # currently _CA_to_sidechains is based on normalized CA coordinates instead of the absolute ones
                    sidec_CA_relations_label = self._CA_to_sidechains(original_X_ca, original_sidec, residue_list)[mask]

                sidec_label = torch.cat([sidec_seq_max_label.unsqueeze(-2), sidec_seq_centroid_label.unsqueeze(-2), sidec_seq_mass_label.unsqueeze(-2), sidec_CA_relations_label], dim=-2)
            else:
                sidec_label = torch.empty(0, device=self.device)

            if self.whether_AA_prediction:
                AA_prediction_label = aatype_onehot[mask].float()
                aatype_onehot[mask] = 0
            else:
                AA_prediction_label = aatype_onehot[mask].float()

            #两个ESM2对齐函数
            def parse_res_idx(res_idx_list):
                """
                支持 A_11A 这种编号，自动取数字部分。
                """
                clean_indices = []
                for idx in res_idx_list:
                    if isinstance(idx, str):
                        match = re.search(r'(\d+)', idx)  # 提取编号中的数字部分
                        if match:
                            clean_indices.append(int(match.group(1)))
                        else:
                            print(f"警告：无法解析编号 {idx}，已跳过。")
                    else:
                        clean_indices.append(int(idx))
                return clean_indices

            def align_esm2_features_with_padding(res_idx_list, esm_feat_all, device='cpu'):
                """
                按res_idx_list编号顺序，获取对应的ESM2特征。
                有特征用真实值，编号越界则补零。

                :param res_idx_list: ['A_1', 'A_2', 'B_3'] 格式
                :param esm_feat_all: np.ndarray，(L, 1280) ESM特征矩阵
                :param device: torch设备
                :return: esm_tensor，shape (len(res_idx_list), 1280)
                """
                esm_feat_all = np.asarray(esm_feat_all)
                parsed_indices = np.array(parse_res_idx(res_idx_list)) - 1  # 转0-based索引
                output = np.zeros((len(parsed_indices), esm_feat_all.shape[1]), dtype=np.float32)

                for i, idx in enumerate(parsed_indices):
                    if 0 <= idx < esm_feat_all.shape[0]:
                        output[i] = esm_feat_all[idx]
                    else:
                        output[i] = 0  # 超出编号，补0

                esm_tensor = torch.tensor(output, dtype=torch.float32).to(device)
                return esm_tensor

            # def normalize_features(tensor):
            #     """
            #     按列进行标准化，均值0，标准差1，避免梯度不稳定。
            #     """
            #     mean = tensor.mean(dim=0, keepdim=True)
            #     std = tensor.std(dim=0, keepdim=True) + 1e-8  # 防止除零
            #     return (tensor - mean) / std

            if self.whether_CG_feature:

                #protrans优化拼接方式
                prottrans_path = self.output_prottrans + name + ".npy"
                prottrans_feat_all = np.load(prottrans_path, allow_pickle=True)
                prottrans_feat = align_esm2_features_with_padding(
                    res_idx_list=protein['res_idx_list'],
                    esm_feat_all=prottrans_feat_all,
                    device=self.device
                )

                # # ESM2特征
                # residue_num = len(protein['res_idx_list'])
                # esm_path = self.output_esm2 + name + ".npy"
                # try:
                #     esm_feat_all = np.load(esm_path, allow_pickle=True)
                # except FileNotFoundError:
                #     print(f"[跳过] 未找到 ESM2 特征文件: {esm_path}")
                #     return None  # 或者 raise/continue
                # # 自动补零（如果长度不足）
                # if esm_feat_all.shape[0] < residue_num:
                #     pad = np.zeros((residue_num, esm_feat_all.shape[1]), dtype=np.float32)
                #     pad[:esm_feat_all.shape[0]] = esm_feat_all
                #     esm_feat = torch.tensor(pad, dtype=torch.float32).to(self.device)
                # else:
                #     esm_feat = torch.tensor(esm_feat_all[:residue_num], dtype=torch.float32).to(self.device)
                # #ESM2优化拼接方式
                # esm_path = self.output_esm2 + name + ".npy"
                # esm_feat_all = np.load(esm_path, allow_pickle=True)
                # esm_feat = align_esm2_features_with_padding(
                #     res_idx_list=protein['res_idx_list'],
                #     esm_feat_all=esm_feat_all,
                #     device=self.device
                # )

                # # dssp优化拼接方式
                # dssp_path = self.output_dssp + name + ".npy"
                # dssp_feat_all = np.load(dssp_path, allow_pickle=True)
                # dssp_feat = align_esm2_features_with_padding(
                #     res_idx_list=protein['res_idx_list'],
                #     esm_feat_all=dssp_feat_all,
                #     device=self.device
                # )


                cg_feature = protein['cg_feature']
                pos_feats_num = torch.as_tensor([9, 12, 6, 3, 2], device=self.device, dtype=torch.int64)  # feature number for each position of cg features (5 pos in total)
                if self.CG_encoding_type == 'sincos':
                    cg_feature = (torch.as_tensor(cg_feature, device=self.device, dtype=torch.float32) / pos_feats_num) * 6.283
                    cg_feature = torch.cat([torch.sin(cg_feature), torch.cos(cg_feature)], dim=-1)
                elif self.CG_encoding_type == 'onehot':
                    cg_feature = torch.LongTensor(cg_feature).to(self.device)
                    cg_feature = torch.cat([F.one_hot(cg_feature[:, i], num_classes=pos_feats_num[i]) for i in range(pos_feats_num.size(0))], dim=-1).float()
                else:
                    cg_feature = torch.as_tensor(cg_feature, device=self.device, dtype=torch.float32) / pos_feats_num
                assert aatype_onehot.size(0) == cg_feature.size(0)  # check for the size of cg_feature

                if self.CG_mask == True:
                    CG_label = cg_feature[mask]
                    cg_feature[mask] = 0
                node_s = torch.cat([aatype_onehot,  new_dihedrals, chainid_seq.unsqueeze(-1), cg_feature,  prottrans_feat], dim=-1)
            else:

                #protrans优化拼接方式
                prottrans_path = self.output_prottrans + name + ".npy"
                prottrans_feat_all = np.load(prottrans_path, allow_pickle=True)
                prottrans_feat = align_esm2_features_with_padding(
                    res_idx_list=protein['res_idx_list'],
                    esm_feat_all=prottrans_feat_all,
                    device=self.device
                )

                # #esm2优化拼接方式
                # esm_path = self.output_esm2 + name + ".npy"
                # esm_feat_all = np.load(esm_path, allow_pickle=True)
                # esm_feat = align_esm2_features_with_padding(
                #     res_idx_list=protein['res_idx_list'],
                #     esm_feat_all=esm_feat_all,
                #     device=self.device
                # )

                # #dssp优化拼接方式
                # dssp_path = self.output_dssp + name + ".npy"
                # dssp_feat_all = np.load(dssp_path, allow_pickle=True)
                # dssp_feat = align_esm2_features_with_padding(
                #     res_idx_list=protein['res_idx_list'],
                #     esm_feat_all=dssp_feat_all,
                #     device=self.device
                # )



                node_s = torch.cat([aatype_onehot, new_dihedrals, chainid_seq.unsqueeze(-1),  prottrans_feat], dim=-1)

            node_v = torch.cat([new_orientations, new_sidechains.unsqueeze(-2), sidec_seq_max.unsqueeze(-2), sidec_seq_centroid.unsqueeze(-2), sidec_seq_mass.unsqueeze(-2), sidec_CA_relations, new_X_ca.unsqueeze(-2)], dim=-2)
            edge_s = torch.cat([new_rbf, new_pos_embeddings], dim=-1)
            edge_v = _normalize(new_E_vectors).unsqueeze(-2)
            mask = torch.as_tensor(mask, device=self.device) # transform to tensor for if self.whether_spatial_graph: letting PyG Data to stack masks of multiple proteins (as a complete tensor) correctly

            if self.whether_spatial_graph:
                extra_edge_s = torch.cat([extra_rbf, extra_pos_embeddings], dim=-1)
                extra_edge_v = _normalize(extra_E_vectors).unsqueeze(-2)
                if self.whether_CG_feature and self.CG_mask:
                    node_s, node_v, edge_s, edge_v,  sidec_label, original_ca_label, new_ca_label, AA_prediction_label, extra_edge_s, extra_edge_v, CG_label = map(
                        torch.nan_to_num, (node_s, node_v, edge_s, edge_v, sidec_label, original_ca_label, new_ca_label, AA_prediction_label, extra_edge_s, extra_edge_v, CG_label))
                    data = torch_geometric.data.Data(node_s=node_s, node_v=node_v, edge_s=edge_s, edge_v=edge_v,
                                                     sidec_label=sidec_label, original_ca_label=original_ca_label, new_ca_label=new_ca_label, AA_prediction_label=AA_prediction_label, edge_index=new_edge_index, mask=mask,
                                                     extra_edge_index=extra_edge_index, extra_edge_s=extra_edge_s, extra_edge_v=extra_edge_v, CG_label=CG_label)
                else:
                    node_s, node_v, edge_s, edge_v,  sidec_label, original_ca_label, new_ca_label, AA_prediction_label, extra_edge_s, extra_edge_v = map(
                        torch.nan_to_num, (node_s, node_v, edge_s, edge_v, sidec_label, original_ca_label, new_ca_label, AA_prediction_label, extra_edge_s, extra_edge_v))
                    data = torch_geometric.data.Data(node_s=node_s, node_v=node_v, edge_s=edge_s, edge_v=edge_v,
                                                     sidec_label=sidec_label, original_ca_label=original_ca_label, new_ca_label=new_ca_label, AA_prediction_label=AA_prediction_label, edge_index=new_edge_index, mask=mask,
                                                     extra_edge_index=extra_edge_index, extra_edge_s=extra_edge_s, extra_edge_v=extra_edge_v)

            else:
                if self.whether_CG_feature and self.CG_mask:
                    node_s, node_v, edge_s, edge_v,  sidec_label, original_ca_label, new_ca_label, AA_prediction_label, CG_label = map(
                        torch.nan_to_num, (node_s, node_v, edge_s, edge_v, sidec_label, original_ca_label, new_ca_label, AA_prediction_label, CG_label))
                    __getitem__ = torch_geometric.data.Data(node_s=node_s, node_v=node_v, edge_s=edge_s, edge_v=edge_v, sidec_label=sidec_label,
                                                     original_ca_label=original_ca_label, new_ca_label=new_ca_label, AA_prediction_label=AA_prediction_label, edge_index=new_edge_index, mask=mask, CG_label=CG_label)
                else:
                    node_s, node_v, edge_s, edge_v,  sidec_label, original_ca_label, new_ca_label, AA_prediction_label = map(
                        torch.nan_to_num, (node_s, node_v, edge_s, edge_v, sidec_label, original_ca_label, new_ca_label, AA_prediction_label))
                    data = torch_geometric.data.Data(node_s=node_s, node_v=node_v, edge_s=edge_s, edge_v=edge_v,
                                                     sidec_label=sidec_label, original_ca_label=original_ca_label, new_ca_label=new_ca_label, AA_prediction_label=AA_prediction_label, edge_index=new_edge_index, mask=mask)
                    # Data(edge_index=[2, 3780], name='1a0a_1', node_s=[126, 29], node_v=[126, 9, 3], edge_s=[3780, 32], edge_v=[3780, 1, 3], SASA_label=[19], sidec_label=[19, 5, 3], X_ca_label=[19, 3], mask=[126])

            return data

    def centroid(self, coords):

        coords = coords.view(-1, 3).mean(axis=0)
        return coords

    def _positional_embeddings(self, edge_index, num_embeddings=None, period_range=[2, 1000]):

        num_embeddings = num_embeddings or self.num_positional_embeddings  # 16
        d = edge_index[0] - edge_index[1]

        frequency = torch.exp(
            torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=self.device)
            * -(np.log(10000.0) / num_embeddings)
        )
        angles = d.unsqueeze(-1) * frequency
        E = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        return E

    def _dihedrals(self, X, eps=1e-7):
        X = torch.reshape(X[:, :3], [3*X.shape[0], 3])
        dX = X[1:] - X[:-1] # Ca1, C1, N2, Ca2, C2, N3, Ca3, C3 # N1, Ca1, C1, N2, Ca2, C2, N3, Ca3

        U = _normalize(dX, dim=-1)

        u_2 = U[:-2] # these operations are used in the sample dimension
        u_1 = U[1:-1]
        u_0 = U[2:]

        n_2 = _normalize(torch.cross(u_2, u_1,dim=-1), dim=-1) # calculate the cross product, and then do the normalization for it
        n_1 = _normalize(torch.cross(u_1, u_0,dim=-1), dim=-1)

        cosD = torch.sum(n_2 * n_1, -1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        # sign函数（-1-0-1）（感觉用处主要是为后面返回的弧度区分正负（根据在化学中使用二面角的定义），https://en.wikipedia.org/wiki/Dihedral_angle），acos：computes the inverse cosine of each element in input（返回的是弧度）
        D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)

        D = F.pad(D, [1, 2]) # 相当于在生成的一维D（各二面角）的基础上在最前面填一个0，在最后填两个0，感觉就是在整个计算过程中，对于一个蛋白质，计算其中各氨基酸的二面角时，缺少了phi[0], psi[-1], omega[-1]，然后使用0进行填补

        D = torch.reshape(D, [-1, 3]) # 将φi, ψi, ωi的特征赋给每一个氨基酸（在当前scheme下，所有蛋白质的第一个氨基酸和最后的一个氨基酸会一共缺失三个特征：phi[0], psi[-1], omega[-1]）
        D_features = torch.cat([torch.cos(D), torch.sin(D)], 1)
        return D_features

    def _orientations(self, X):
        forward = _normalize(X[1:] - X[:-1])
        backward = _normalize(X[:-1] - X[1:])
        forward = F.pad(forward, [0, 0, 0, 1])  # [274, 3]，在最下面填一层0，因为感觉第一个值没有计算
        backward = F.pad(backward, [0, 0, 1, 0])  # [274, 3]，在最上面填一层0，最后一个值没有计算
        return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)

    def _sidechains(self, X):
        # torch.Size([166, 4, 3]) (for N, Ca, C, O)
        n, origin, c = X[:, 0], X[:, 1], X[:, 2]
        c, n = _normalize(c - origin), _normalize(n - origin)
        bisector = _normalize(c + n)
        perp = _normalize(torch.cross(c, n,dim=-1))
        vec = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
        return vec

    def _CA_to_sidechains(self, CA, sidec, residue_list):
        assert CA.size(0) == len(residue_list) # one CA corresponds to one residue_list element
        vec = []
        for i in range(len(residue_list)):
            if residue_list[i] in sidec.keys():
                forward = torch.mean(_normalize(sidec[residue_list[i]] - CA[i]), dim=0, keepdim=True)
                backward = torch.mean(_normalize(CA[i] - sidec[residue_list[i]]), dim=0, keepdim=True)
                overall = torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)
                vec.append(overall)
            else:
                overall = torch.zeros(1, 2, 3).to(self.device)
                vec.append(overall)

        return torch.cat(vec, dim=0)

def _rbf(D, D_min=0., D_max=20., D_count=16, device='cpu'):
    D_mu = torch.linspace(D_min, D_max, D_count, device=device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)

    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    # print('RBF.size():', RBF.size()) # torch.Size([2460, 16])
    return RBF

def _normalize(tensor, dim=-1):
    return torch.nan_to_num(
        torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True)))

def convert_coords_format(data):
    """ 将 coords 从 dict 转换为 list(zip(N, CA, C, O)) 格式 """
    if "coords" in data:
        coords_dict = data["coords"]
        data["coords"] = list(zip(coords_dict["N"], coords_dict["CA"], coords_dict["C"], coords_dict["O"]))
    return data
# ================== 修改后的 PairGraphDataset ==================
class PairGraphDataset(PretrainingGraphDataset):
    """
    处理野生型-突变型蛋白质对，构建双输入图数据集
    """

    def __init__(self, jsonl_path, device='cpu',output_esm2 = None,output_dssp = None,output_prottrans = None):#cpu
        # 设置 whether_spatial_graph 为 True，确保 extra_edge 信息被生成
        super().__init__(
            data_list=[],  # 无需实际数据，因为我们会直接处理传入的pair
            noise_type='none',  # 关闭噪声
            noise=0.0,
            mask_prob=0.0,  # 关闭掩码
            only_CA=True,
            if_sidec_noise=False,
            device=device,
            whether_AA_prediction=False,
            whether_spatial_graph=True,  # ★ 修改点：启用空间图信息
            whether_sidec_prediction=False,
        )
        self.device = torch.device(device)
        self.pairs = []
        device = 'cpu'
        # self.output_esm2 = output_esm2
        # self.output_dssp = output_dssp
        self.output_prottrans = output_prottrans
        with open(jsonl_path, 'r') as f:
            lines = f.readlines()
        print(f"构图使用: {device}")
        for line in tqdm.tqdm(lines, desc="生成图结构"):
            data_json = json.loads(line)
            # 确保 wild/mutant 数据包含 name
            assert 'name' in data_json["wild"], "wild 数据缺少 name 字段！"
            assert 'name' in data_json["mutant"], "mutant 数据缺少 name 字段！"
            # 检查数据是否包含必要的字段
            if "wild" not in data_json or "mutant" not in data_json or "label" not in data_json:
                raise ValueError("JSON条目缺少'wild'、'mutant'或'label'字段")
            # 预处理 wild 和 mutant
            wild_data = convert_coords_format(data_json["wild"])
            mutant_data = convert_coords_format(data_json["mutant"])

            # 生成图结构
            wild_graph = self._featurize_as_graph(data_json["wild"], 0)
            mutant_graph = self._featurize_as_graph(data_json["mutant"], 0)

            # 新增代码：给图对象添加 name 属性
            wild_graph.name = data_json["wild"]["name"]
            mutant_graph.name = data_json["mutant"]["name"]

            self.pairs.append({
                "wild": wild_graph,
                "mutant": mutant_graph,
                "label": torch.tensor(data_json["label"], dtype=torch.float32, device=self.device)
            })

    def __len__(self):
        return len(self.pairs)


    def __getitem__(self, idx):
        pair = self.pairs[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)  # 确保标签是 Long 类型张量
        wild_data = self.wild_data[idx]
        mutant_data = self.mutant_data[idx]

        # 确保数据在正确的设备上
        wild_data = wild_data.to(self.device)
        mutant_data = mutant_data.to(self.device)
        label = label.to(self.device)
        return {"wild": pair["wild"], "mutant": pair["mutant"], "label": pair["label"]}

# ================== 主要修改点 ：主函数测试 ==================
if __name__ == '__main__':
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device( "cpu")

    # 直接在代码里指定 mutation_pairs.jsonl 文件路径
    mutation_file = "/home/zjb/project/test_GVP/Test_protein_data/data/mutation_pairs.jsonl"
    # mutation_file = "/data1/zhangjinbo/project/test_GVP/Test_protein_data/data/mutation_pairs.jsonl"

    dataset = PairGraphDataset(mutation_file)
    print(f"Loaded {len(dataset)} mutation pairs.")

    # 测试输出第一个 mutation pair 的图结构
    wild_graph, mutant_graph, label = dataset[0]
    print("Wild-type protein graph structure:")
    print("Wild-type protein name:", wild_graph.name)  # 新增：输出 wild 型名称
    print(wild_graph)


    print("Mutant protein graph structure:")
    print("Mutant protein name:", mutant_graph.name)  # 新增：输出 mutant 型名称
    print(mutant_graph)

    print("Mutation Label:", label)


