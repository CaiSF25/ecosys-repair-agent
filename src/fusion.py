# src/fusion.py
"""
Orthogonal Sequential Fusion (OSF) 模块

功能：
- 对每个模态（指标）以窗口为输入做编码（1D-CNN 或 MLP）
- 逐模态顺序融合：对新模态编码 z 做投影减除（正交化） -> z_orth = z - proj(z, fused)
  然后用 gate 学习融合权重 fused = fused + gate * z_orth
- 支持按用户给定顺序或自动排序（按模态方差）
- 支持把模态分组（groups=int 或 list[list[int]]），先组内融合，再组间融合
- 支持返回 node-level embeddings（即每模态的编码向量）与全局 fused vector
- forward(x, debug=False) 若 debug=True 会返回 orthogonality diagnostics（list of dot products）

接口：
  model = OSFFusion(window_len, n_modalities, feat_dim=64, encoder_mode='cnn', ...)
  fused = model(x)  # x: (batch, window_len, n_modalities) -> fused: (batch, feat_dim)
  fused, node_embs = model(x, return_node_level=True)
  debug_dict = model(x, debug=True)
"""

from typing import Optional, List, Union, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityEncoder(nn.Module):
    def __init__(self, window_len: int, out_dim: int, mode: str = "cnn"):
        """
        mode: 'cnn' or 'mlp'
        Input: (batch, window_len)
        Output: (batch, out_dim)
        """
        super().__init__()
        self.mode = mode
        self.out_dim = out_dim
        if mode == "cnn":
            # small 1D conv encoder
            self.net = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),  # -> (batch, 32, 1)
                nn.Flatten(),             # -> (batch, 32)
                nn.Linear(32, out_dim),
                nn.ReLU()
            )
        elif mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(window_len, max(window_len // 2, out_dim)),
                nn.ReLU(),
                nn.Linear(max(window_len // 2, out_dim), out_dim),
                nn.ReLU()
            )
        else:
            raise ValueError("encoder mode must be 'cnn' or 'mlp'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window_len)
        if self.mode == "cnn":
            x = x.unsqueeze(1)  # (batch, 1, window_len)
            return self.net(x)
        else:
            return self.net(x)


class OSFFusion(nn.Module):
    def __init__(
        self,
        window_len: int,
        n_modalities: int,
        feat_dim: int = 64,
        encoder_mode: str = "cnn",
        groups: Optional[Union[int, List[List[int]]]] = None,
        order: Optional[Union[str, List[int]]] = "auto",
        eps: float = 1e-8,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            window_len: 每个模态输入序列长度（例如 30 年 -> 30）
            n_modalities: 模态数量（指标个数）
            feat_dim: 输出特征维度
            encoder_mode: 'cnn' or 'mlp'
            groups: None（不分组） / int（分成 groups 个均匀组） / list[list[int]]（用户自定义索引组）
            order: 'auto'（按方差从大到小）或一个 length n_modalities 的索引列表表示处理顺序
            eps: 防止除 0
        """
        super().__init__()
        self.window_len = window_len
        self.n = n_modalities
        self.feat_dim = feat_dim
        self.eps = eps
        self.device = device if device is not None else torch.device("cpu")

        # create encoders (one per modality)
        self.encoders = nn.ModuleList([ModalityEncoder(window_len, feat_dim, mode=encoder_mode) for _ in range(n_modalities)])

        # gate network maps concat([fused, z_orth]) -> (feat_dim) gate in (0,1)
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.Sigmoid()
        )

        # grouping config
        if groups is None:
            self.groups = None
        elif isinstance(groups, int):
            if groups <= 0 or groups > n_modalities:
                raise ValueError("groups must be between 1 and n_modalities")
            # split indices into roughly equal groups
            idxs = list(range(n_modalities))
            k = groups
            base = n_modalities // k
            rem = n_modalities % k
            groups_list = []
            ptr = 0
            for gi in range(k):
                size = base + (1 if gi < rem else 0)
                groups_list.append(idxs[ptr:ptr+size])
                ptr += size
            self.groups = groups_list
        else:
            # assume user provided list[list[int]]
            # basic validation
            assert isinstance(groups, list)
            self.groups = groups

        # order processing setting
        self.order = order

    def _determine_order(self, x: torch.Tensor) -> List[int]:
        """
        If order == 'auto', determine order of modalities by their variance across batch+time.
        x: (batch, window_len, n_modalities)
        return: list of indices length n_modalities
        """
        if isinstance(self.order, list):
            if len(self.order) != self.n:
                raise ValueError("Provided order list length must equal n_modalities")
            return self.order
        if self.order == "auto":
            # compute variance per modality
            with torch.no_grad():
                # flatten batch and time dims
                b, w, n = x.shape
                mod_flat = x.permute(2, 0, 1).reshape(n, -1)  # (n, b*w)
                var = torch.var(mod_flat, dim=1)
                order_idx = torch.argsort(var, descending=True).tolist()
                return order_idx
        elif isinstance(self.order, str) and self.order != "auto":
            raise ValueError("order string must be 'auto' or a list")
        else:
            # fallback: natural order
            return list(range(self.n))

    def _encode_modalities(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode each modality independently.
        Input x: (batch, window_len, n_modalities)
        Returns:
           z_all: (batch, n_modalities, feat_dim)
        """
        b, w, n = x.shape
        device = x.device
        encs = []
        for i in range(n):
            modal_seq = x[:, :, i]  # (batch, window_len)
            z = self.encoders[i](modal_seq)  # (batch, feat_dim)
            encs.append(z.unsqueeze(1))
        z_all = torch.cat(encs, dim=1)  # (batch, n_modalities, feat_dim)
        return z_all

    def forward(
        self,
        x: torch.Tensor,
        return_node_level: bool = False,
        debug: bool = False
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        x: (batch, window_len, n_modalities)
        return_node_level: 如果 True, 返回 (fused, node_embeddings) 其中 node_embeddings 是编码后的 z_all (batch, n_modalities, feat_dim)
        debug: 如果 True，返回字典包含 orthogonality diagnostics：list of tensors (batch,) 表示对每个模态 <fused_before, z_orth>
        Returns:
            默认返回 fused: Tensor (batch, feat_dim)
            若 return_node_level=True 返回 (fused, node_embeddings)
            若 debug=True 返回 dict {'fused':..., 'node_embeddings':..., 'orth': [...]}
        """
        assert x.dim() == 3 and x.shape[2] == self.n, "输入 x 必须为 (batch, window_len, n_modalities)"
        b, w, n = x.shape
        device = x.device

        # encode modalities
        z_all = self._encode_modalities(x)  # (b, n, feat_dim)

        # grouping processing
        if self.groups is None:
            # single group containing all indices
            groups = [list(range(n))]
        else:
            groups = self.groups

        # determine order (applies to modalities or groups)
        modality_order = self._determine_order(x)  # list of modality indices length n

        # if grouping, map group-level order by average modality variance inside each group when order=='auto'
        if self.groups is not None and isinstance(self.order, str) and self.order == "auto":
            # compute group score as mean var of its members
            with torch.no_grad():
                # flatten
                mod_flat = x.permute(2, 0, 1).reshape(n, -1)  # (n, b*w)
                var = torch.var(mod_flat, dim=1)  # (n,)
                group_scores = []
                for g in groups:
                    group_scores.append(var[g].mean().item())
                group_order = sorted(range(len(groups)), key=lambda i: group_scores[i], reverse=True)
        else:
            # default group order: as listed
            group_order = list(range(len(groups)))

        # fusion: if groups >1, first fuse inside each group, producing group_feats list
        group_feats = []
        ortho_info_all = []  # store orthogonality diagnostics if debug
        for gi in group_order:
            idxs = groups[gi]
            # process modalities in this group in modality_order restricted to idxs
            # build order within group
            if isinstance(self.order, list):
                # user provided full modality order - keep relative order
                ord_in_group = [i for i in self.order if i in idxs]
            elif self.order == "auto":
                ord_in_group = [i for i in modality_order if i in idxs]
            else:
                ord_in_group = idxs

            fused = torch.zeros(b, self.feat_dim, device=device)
            # list to record orth dot products for this group
            ortho_info_group = []
            for mod_idx in ord_in_group:
                z = z_all[:, mod_idx, :]  # (b, feat_dim)
                denom = (fused.pow(2).sum(dim=1, keepdim=True) + self.eps)  # (b,1)
                numer = (z * fused).sum(dim=1, keepdim=True)  # (b,1)
                proj = fused * (numer / denom)  # (b, feat_dim)
                z_orth = z - proj
                # compute orthogonality diagnostic: dot(fused_before, z_orth) should be ~0
                orth_dot = (fused * z_orth).sum(dim=1)  # (b,)
                ortho_info_group.append(orth_dot.detach().cpu())
                # gate
                gate_in = torch.cat([fused, z_orth], dim=1)  # (b, 2*feat)
                g = self.gate(gate_in)  # (b, feat_dim) in (0,1)
                fused = fused + g * z_orth
            group_feats.append(fused)  # per-group fused vector (b, feat_dim)
            ortho_info_all.append(ortho_info_group)

        # if single group, final fused is group_feats[0]
        if len(group_feats) == 1:
            final_fused = group_feats[0]
        else:
            # fuse group_feats sequentially (same orth+gate logic)
            fused = torch.zeros(b, self.feat_dim, device=device)
            ortho_info_groups2 = []
            # process groups in group_order again
            for gi in range(len(group_feats)):
                gfeat = group_feats[gi]  # (b, feat_dim)
                denom = (fused.pow(2).sum(dim=1, keepdim=True) + self.eps)
                numer = (gfeat * fused).sum(dim=1, keepdim=True)
                proj = fused * (numer / denom)
                z_orth = gfeat - proj
                orth_dot = (fused * z_orth).sum(dim=1)
                ortho_info_groups2.append(orth_dot.detach().cpu())
                gate_in = torch.cat([fused, z_orth], dim=1)
                g = self.gate(gate_in)
                fused = fused + g * z_orth
            final_fused = fused
            # append group->group orth info
            ortho_info_all.append(ortho_info_groups2)

        # assemble outputs
        if debug:
            # convert ortho_info_all into a clean structure: list of lists of tensors
            debug_dict = {
                "fused": final_fused,
                "node_embeddings": z_all,  # per-modality encoded vectors before fusion
                "orth": ortho_info_all
            }
            return debug_dict

        if return_node_level:
            return final_fused, z_all
        else:
            return final_fused
