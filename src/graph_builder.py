# src/graph_builder.py
"""
动态图构建工具

提供：
- rolling_corr_adj: 基线方法，基于每个窗口内各指标的 Pearson 相关系数构建邻接矩阵序列
- dtw_adj: 基于每窗口 DTW 距离构建相似度矩阵（距离->相似度映射）
- EdgePredictor: 学习型边预测器（小型 MLP），并提供训练辅助函数
- 工具函数：symmetrize, row_normalize, add_self_loop, numpy->torch 转换等

输入约定：
- windows: numpy array, shape (n_windows, window_len, n_nodes)
  其中 "n_nodes" 对应指标数量（每个指标作为图中一个节点）
- 返回 adjs: numpy array, shape (n_windows, n_nodes, n_nodes), 每个矩阵已对称化并可选归一化
"""

from typing import Optional, List, Tuple, Callable, Any
import numpy as np
import math
from tqdm import trange

# 若要训练 EdgePredictor，我们用 PyTorch
import torch
import torch.nn as nn
import torch.optim as optim


def symmetrize(a: np.ndarray) -> np.ndarray:
    """对称化矩阵： (A + A^T) / 2"""
    return (a + a.T) / 2.0


def add_self_loop(a: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """在对角线上加 self-loop（加权）"""
    a = a.copy()
    n = a.shape[0]
    a[np.arange(n), np.arange(n)] = a[np.arange(n), np.arange(n)] + weight
    return a


def row_normalize(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """行归一化，使每行和为 1（若行和为 0 则保留 0 行）"""
    a = a.copy().astype(float)
    row_sums = a.sum(axis=1, keepdims=True)
    zero_mask = (row_sums == 0)
    row_sums[zero_mask] = 1.0
    a = a / (row_sums + eps)
    # keep zero rows zero
    a[zero_mask[:, 0], :] = 0.0
    return a


def _pearson_correlation_matrix(mat: np.ndarray) -> np.ndarray:
    """
    mat: shape (n_nodes, window_len) -- each row is a time series for one node (feature)
    返回相关矩阵 shape (n_nodes, n_nodes)
    """
    # np.corrcoef returns shape (n_nodes, n_nodes) with rows as variables
    # handle constant rows (std=0) by filling with 0 correlation
    with np.errstate(invalid='ignore'):
        corr = np.corrcoef(mat)
    # replace NaN with 0
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr


def rolling_corr_adj(
    windows: np.ndarray,
    topk: Optional[int] = 5,
    threshold: Optional[float] = None,
    absolute: bool = True,
    add_self_loops: bool = True,
    self_loop_weight: float = 0.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    基于每个窗口内的 Pearson 相关构建邻接矩阵序列。

    Args:
        windows: (n_windows, window_len, n_nodes)
        topk: 若提供，则每行只保留 topk 的边（包含自环与否视实现），其余置 0。
        threshold: 若提供，则保留 abs(corr) >= threshold 的边（与 topk 可以组合）
        absolute: 是否取 abs(corr)（通常是）
        add_self_loops: 是否在对角线上加 self loop
        self_loop_weight: self-loop 增加权重（若为 0 则不改变原对角）
        normalize: 是否对行做归一化（行和为 1）
    Returns:
        adjs: numpy array shape (n_windows, n_nodes, n_nodes)
    """
    n_windows, wlen, n_nodes = windows.shape
    adjs = np.zeros((n_windows, n_nodes, n_nodes), dtype=float)
    for i in range(n_windows):
        mat = windows[i].T  # (n_nodes, wlen)
        corr = _pearson_correlation_matrix(mat)
        if absolute:
            corr = np.abs(corr)
        # zero diagonal? keep as is
        # apply threshold
        if threshold is not None:
            mask = corr >= threshold
            corr = corr * mask
        # keep topk per row
        if topk is not None and topk < n_nodes:
            mat_keep = np.zeros_like(corr)
            for u in range(n_nodes):
                row = corr[u].copy()
                # include self maybe, but we want topk neighbors (including self optionally)
                idxs = np.argsort(-row)[:topk]
                mat_keep[u, idxs] = corr[u, idxs]
            corr = mat_keep
        # symmetrize
        corr = symmetrize(corr)
        if add_self_loops and self_loop_weight != 0.0:
            corr = add_self_loop(corr, weight=self_loop_weight)
        if normalize:
            corr = row_normalize(corr)
        adjs[i] = corr
    return adjs


# --------------------------
# DTW-based adjacency
# --------------------------
def _dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """
    经典 DTW 动态规划实现（适用于短序列，如年序列 <= few hundreds）
    s1, s2: 1D arrays (length L1, L2)
    返回 dtw distance (float)
    时间复杂度 O(L1*L2)
    """
    L1 = len(s1)
    L2 = len(s2)
    # use float64
    D = np.full((L1 + 1, L2 + 1), np.inf, dtype=float)
    D[0, 0] = 0.0
    for i in range(1, L1 + 1):
        for j in range(1, L2 + 1):
            cost = abs(float(s1[i - 1]) - float(s2[j - 1]))
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[L1, L2])


def dtw_distance_matrix(mat: np.ndarray, max_diag: Optional[int] = None) -> np.ndarray:
    """
    mat: shape (n_nodes, window_len)
    计算 pairwise dtw distances -> returns (n_nodes, n_nodes)
    可选 max_diag：限制对角带宽，若不为 None 则在计算时只考虑 |i-j| <= max_diag 的索引（用于加速/平滑）
    """
    n_nodes = mat.shape[0]
    dist = np.zeros((n_nodes, n_nodes), dtype=float)
    for i in range(n_nodes):
        for j in range(i, n_nodes):
            d = _dtw_distance(mat[i], mat[j])
            dist[i, j] = d
            dist[j, i] = d
    return dist


def dtw_adj(
    windows: np.ndarray,
    topk: Optional[int] = 5,
    sigma: Optional[float] = None,
    similarity_fn: Optional[Callable[[float, float], float]] = None,
    add_self_loops: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    基于 DTW 距离构建相似度矩阵（距离 -> 相似度）

    Args:
        windows: (n_windows, window_len, n_nodes)
        topk: 保留每行 topk（可 None）
        sigma: 若给定，用 exp(-dist / sigma) 转换为相似度；若 None，用 1/(1+dist)
        similarity_fn: 若提供，自定义距离->相似度转换 f(dist) -> sim
    Returns:
        adjs: (n_windows, n_nodes, n_nodes)
    """
    n_windows, wlen, n_nodes = windows.shape
    adjs = np.zeros((n_windows, n_nodes, n_nodes), dtype=float)
    for t in range(n_windows):
        mat = windows[t].T  # (n_nodes, wlen)
        dist = dtw_distance_matrix(mat)
        # map to similarity
        if similarity_fn is not None:
            sim = similarity_fn(dist)
        else:
            if sigma is not None and sigma > 0:
                sim = np.exp(-dist / sigma)
            else:
                sim = 1.0 / (1.0 + dist)
        # keep topk
        if topk is not None and topk < n_nodes:
            sim_keep = np.zeros_like(sim)
            for u in range(n_nodes):
                idxs = np.argsort(-sim[u])[:topk]
                sim_keep[u, idxs] = sim[u, idxs]
            sim = sim_keep
        sim = symmetrize(sim)
        if add_self_loops:
            sim = add_self_loop(sim, weight=0.0)  # keep diag as is if any
        if normalize:
            sim = row_normalize(sim)
        adjs[t] = sim
    return adjs


# --------------------------
# Convert to PyTorch tensor
# --------------------------
def numpy_to_torch_adjs(adjs: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Convert numpy adjs (n_windows, n_nodes, n_nodes) -> torch tensor (n_windows, n_nodes, n_nodes)
    or (batch, seq_len, n_nodes, n_nodes) if input has 4 dims. We'll keep dtype float32.
    """
    device = device if device is not None else torch.device("cpu")
    return torch.tensor(adjs, dtype=torch.float32, device=device)


# --------------------------
# 学习型边预测器（EdgePredictor）
# --------------------------
class EdgePredictor(nn.Module):
    """
    简单的 MLP，用于根据节点对特征预测边权。
    输入可为两个节点的拼接特征（或其他组合），输出一个标量 weight in [0,1]（用 sigmoid）
    """
    def __init__(self, node_feat_dim: int, hidden: int = 64, use_batchnorm: bool = False):
        super().__init__()
        layers = []
        layers.append(nn.Linear(node_feat_dim * 2, hidden))
        layers.append(nn.ReLU())
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden))
        layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, node_pair_feats: torch.Tensor) -> torch.Tensor:
        """
        node_pair_feats: (batch_pairs, node_feat_dim * 2)
        returns: (batch_pairs, 1) raw outputs; apply sigmoid outside if needed
        """
        return self.net(node_pair_feats)


def build_edge_training_data(node_features: np.ndarray, target_adj: np.ndarray, symmetric: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 node_features (n_nodes, feat_dim) 和 target_adj (n_nodes, n_nodes) 生成训练样本
    返回 X_pairs (num_pairs, feat_dim*2), y (num_pairs,)
    如果 symmetric=True，只取上三角或下三角以避免重复
    """
    n_nodes, feat_dim = node_features.shape
    X_list = []
    y_list = []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if symmetric and j <= i:
                continue
            ni = node_features[i]
            nj = node_features[j]
            X_list.append(np.concatenate([ni, nj], axis=0))
            y_list.append(float(target_adj[i, j]))
    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=float)
    return X, y


def train_edge_predictor(
    model: EdgePredictor,
    node_features_list: List[np.ndarray],
    target_adj_list: List[np.ndarray],
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> None:
    """
    训练 edge predictor：
    - node_features_list: list of node_features arrays (n_nodes, feat_dim), 多个窗口/样本
    - target_adj_list: list of target adjacency matrices (n_nodes, n_nodes), 与 node_features_list 对应
    """
    device = device if device is not None else torch.device("cpu")
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # 构造全量训练集（可能很大）——这里简单把所有窗口的上三角拼起来
    X_all = []
    y_all = []
    for nf, ta in zip(node_features_list, target_adj_list):
        Xp, yp = build_edge_training_data(nf, ta, symmetric=True)
        X_all.append(Xp)
        y_all.append(yp)
    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    N = X_all.shape[0]
    idxs = np.arange(N)
    X_tensor = torch.tensor(X_all, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_all.reshape(-1, 1), dtype=torch.float32, device=device)

    for ep in range(epochs):
        # shuffle
        np.random.shuffle(idxs)
        running_loss = 0.0
        for start in range(0, N, batch_size):
            batch_idx = idxs[start:start+batch_size]
            xb = X_tensor[batch_idx]
            yb = y_tensor[batch_idx]
            pred = model(xb)
            pred_sig = torch.sigmoid(pred)  # map to (0,1)
            loss = loss_fn(pred_sig, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += loss.item() * xb.shape[0]
        if verbose and ((ep + 1) % max(1, epochs // 10) == 0 or ep == 0):
            print(f"Epoch {ep+1}/{epochs} loss={running_loss / N:.6f}")


# --------------------------
# Simple test helper: validate adjacency on synthetic data
# --------------------------
def test_graph_builder_synthetic():
    """
    生成简单合成数据：创建 n_nodes 中的一些节点有相同/相似信号，验证 rolling_corr_adj 能把它们连边
    """
    import numpy as np
    np.random.seed(0)
    n_nodes = 8
    window_len = 20
    n_windows = 5

    # Create base signals
    t = np.linspace(0, 2 * np.pi, window_len)
    base1 = np.sin(t)  # nodes 0,1 are similar
    base2 = np.cos(t)  # nodes 2,3 similar
    windows = np.zeros((n_windows, window_len, n_nodes))
    for w in range(n_windows):
        for n in range(n_nodes):
            if n in (0, 1):
                windows[w, :, n] = base1 + 0.1 * np.random.randn(window_len)
            elif n in (2, 3):
                windows[w, :, n] = base2 + 0.1 * np.random.randn(window_len)
            else:
                windows[w, :, n] = np.random.randn(window_len)
    # compute adjs
    adjs = rolling_corr_adj(windows, topk=2, absolute=True, normalize=True)
    print("adjs shape:", adjs.shape)
    # check adjacency for first window: nodes 0 and 1 should be connected and have large weight
    A0 = adjs[0]
    print("A0:")
    print(A0.round(3))
    # Check if A0[0,1] > 0 and A0[0,1] is among top for row 0
    assert A0[0, 1] > 0 or A0[1, 0] > 0, "nodes 0 and 1 not connected as expected"
    print("test_graph_builder_synthetic passed.")


if __name__ == "__main__":
    test_graph_builder_synthetic()
