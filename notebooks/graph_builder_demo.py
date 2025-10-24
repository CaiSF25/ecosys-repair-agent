# notebooks/graph_builder_demo.py
# %% [markdown]
# # Graph Builder Demo
# 演示如何用 `src/graph_builder.py` 的方法对预处理后的时序滑窗构建动态图邻接矩阵序列。
#
# 包含：
# 1. 生成合成时序数据（和 tests 中类似）
# 2. 用 rolling_corr_adj 构建邻接序列并可视化一两个邻接矩阵
# 3. 用 dtw_adj 构建邻接序列（较慢）并对比
# 4.（可选）用 OSF 输出的 node_embeddings 构建相似度（示例）
#
# 注意：把此文件放到 notebooks/ 下并在 Jupyter 中打开，会把每个 code cell 作为单独执行块

# %%
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
# 将 src 加入 path （如果你从 repo 根目录运行通常不需要）
import sys
sys.path.append("..")
from src.graph_builder import rolling_corr_adj, dtw_adj, numpy_to_torch_adjs

# %%
# 1) 生成合成数据：n_windows=10, window_len=30, n_nodes=12
np.random.seed(42)
n_windows = 6
window_len = 30
n_nodes = 12
t = np.linspace(0, 2*np.pi, window_len)
base_a = np.sin(t)
base_b = np.cos(t)
windows = np.zeros((n_windows, window_len, n_nodes))
for w in range(n_windows):
    for n in range(n_nodes):
        if n in (0,1,2):  # group A
            windows[w, :, n] = base_a + 0.05 * np.random.randn(window_len)
        elif n in (3,4):  # group B
            windows[w, :, n] = base_b + 0.05 * np.random.randn(window_len)
        else:
            windows[w, :, n] = 0.2 * np.random.randn(window_len)

print("windows shape:", windows.shape)

# %%
# 2) 构建基线 rolling Pearson adjacency
adjs_corr = rolling_corr_adj(windows, topk=3, absolute=True, normalize=True)
print("adjs_corr shape:", adjs_corr.shape)

# 可视化第 0 个邻接矩阵
plt.figure(figsize=(5,4))
plt.title("Adjacency matrix (rolling Pearson) - window 0")
plt.imshow(adjs_corr[0], cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# %%
# 3) 构建 DTW-based adjacency（可能慢）
# 这里只演示一个窗口以节约时间
adjs_dtw = dtw_adj(windows[:1], topk=3, sigma=None, normalize=True)
print("adjs_dtw shape:", adjs_dtw.shape)
plt.figure(figsize=(5,4))
plt.title("Adjacency matrix (DTW) - window 0")
plt.imshow(adjs_dtw[0], cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# %%
# 4) 将 numpy adjacency 转为 torch tensor（供模型输入）
import torch
adjs_torch = numpy_to_torch_adjs(adjs_corr)  # shape (n_windows, n_nodes, n_nodes)
print("adjs_torch dtype/device:", adjs_torch.dtype, adjs_torch.device)

# %%
# 5) （可选）若你已经用 OSF 得到 node_embeddings (n_windows, n_nodes, feat_dim),
# 可以对每个窗口对 node_embeddings 做 pairwise cosine similarity 作为邻接，
# 或把 node_embeddings 作为 EdgePredictor 的输入来学习更好的边权。
#
# 示例：cosine sim -> row-normalize
def node_embs_to_cosine_adjs(node_embs):
    # node_embs: (n_windows, n_nodes, feat_dim)
    n_windows, n_nodes, feat_dim = node_embs.shape
    adjs = np.zeros((n_windows, n_nodes, n_nodes))
    for t in range(n_windows):
        X = node_embs[t]  # (n_nodes, feat_dim)
        # normalize rows
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        Xn = X / norms
        sim = Xn.dot(Xn.T)
        sim = np.clip(sim, -1.0, 1.0)
        sim = np.abs(sim)
        sim = (sim + sim.T) / 2.0
        # row normalize
        sim = sim / (sim.sum(axis=1, keepdims=True) + 1e-8)
        adjs[t] = sim
    return adjs

# demo: fake node embeddings
node_embs = np.random.randn(n_windows, n_nodes, 16)
adjs_from_emb = node_embs_to_cosine_adjs(node_embs)
plt.imshow(adjs_from_emb[0], cmap='viridis'); plt.title("Adj from node_embs (cosine)")
plt.colorbar(); plt.show()

# %%
# end of demo
print("demo finished")
