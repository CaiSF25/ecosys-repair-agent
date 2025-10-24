# tests/test_fusion.py
"""
Unit tests for OSFFusion
- 使用合成随机数据（可复现）测试：
  1) 前向输出 shape 正确（fused: (batch, feat_dim)）
  2) 若 return_node_level=True，则 node embeddings shape 为 (batch, n_modalities, feat_dim)
  3) debug=True 时每一步 orthogonality dot product 接近 0（数值误差内）
  4) 支持 encoder_mode = 'cnn' 和 'mlp' 以及 groups 划分
"""

import torch
import numpy as np
import random
from src.fusion import OSFFusion

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def test_shapes_and_orthogonality():
    set_seed(1234)
    batch = 8
    window_len = 20
    n_modalities = 30
    feat_dim = 32

    # synthetic data: (batch, window_len, n_modalities)
    x = torch.randn(batch, window_len, n_modalities)

    # 1) cnn encoder
    model = OSFFusion(window_len=window_len, n_modalities=n_modalities, feat_dim=feat_dim, encoder_mode='cnn')
    out = model(x)  # (batch, feat_dim)
    assert out.shape == (batch, feat_dim), f"cnn fused shape unexpected: {out.shape}"

    fused, node_embs = model(x, return_node_level=True)
    assert fused.shape == (batch, feat_dim), f"fused shape unexpected: {fused.shape}"
    assert node_embs.shape == (batch, n_modalities, feat_dim), f"node_embs shape unexpected: {node_embs.shape}"

    # debug orthogonality
    dbg = model(x, debug=True)
    assert 'orth' in dbg and 'fused' in dbg and 'node_embeddings' in dbg
    # dbg['orth'] is a list structure; check that each stored orth dot is close to 0
    orth_all = dbg['orth']  # nested lists (per group, per modality inside group) with tensors shape (batch,)
    max_abs = 0.0
    for group_entry in orth_all:
        # group_entry can be list of tensors (per-modality) or list of lists for group->group
        if isinstance(group_entry, list):
            for elem in group_entry:
                if isinstance(elem, list):
                    # nested deeper
                    for sub in elem:
                        max_abs = max(max_abs, sub.abs().max().item())
                else:
                    max_abs = max(max_abs, elem.abs().max().item())
        else:
            # unlikely
            pass
    print("max orth dot (cnn):", max_abs)
    assert max_abs < 1e-5, f"cnn orthogonality check failed: max_abs={max_abs}"

    # 2) mlp encoder
    set_seed(2025)
    model2 = OSFFusion(window_len=window_len, n_modalities=n_modalities, feat_dim=feat_dim, encoder_mode='mlp')
    out2 = model2(x)
    assert out2.shape == (batch, feat_dim), f"mlp fused shape unexpected: {out2.shape}"
    dbg2 = model2(x, debug=True)
    # test orth values
    orth_all2 = dbg2['orth']
    max_abs2 = 0.0
    for group_entry in orth_all2:
        if isinstance(group_entry, list):
            for elem in group_entry:
                if isinstance(elem, list):
                    for sub in elem:
                        max_abs2 = max(max_abs2, sub.abs().max().item())
                else:
                    max_abs2 = max(max_abs2, elem.abs().max().item())
    print("max orth dot (mlp):", max_abs2)
    assert max_abs2 < 1e-5, f"mlp orthogonality check failed: max_abs2={max_abs2}"

    # 3) grouping test: split into 3 groups
    set_seed(777)
    model3 = OSFFusion(window_len=window_len, n_modalities=n_modalities, feat_dim=feat_dim, encoder_mode='cnn', groups=3)
    out3 = model3(x, return_node_level=False)
    assert out3.shape == (batch, feat_dim), "group fusion output shape wrong"

    dbg3 = model3(x, debug=True)
    orth_all3 = dbg3['orth']
    max_abs3 = 0.0
    for group_entry in orth_all3:
        if isinstance(group_entry, list):
            for elem in group_entry:
                if isinstance(elem, list):
                    for sub in elem:
                        max_abs3 = max(max_abs3, sub.abs().max().item())
                else:
                    max_abs3 = max(max_abs3, elem.abs().max().item())
    print("max orth dot (groups=3):", max_abs3)
    assert max_abs3 < 1e-5, f"groups orthogonality failed: {max_abs3}"

    print("OSFFusion tests passed ✅")

if __name__ == "__main__":
    test_shapes_and_orthogonality()
