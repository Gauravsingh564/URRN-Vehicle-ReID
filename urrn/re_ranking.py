"""Flip test-time augmentation and k-reciprocal re-ranking.

Re-ranking follows Zhong et al., "Re-ranking Person Re-identification with
k-reciprocal Encoding", CVPR 2017.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_tta_features(model, lr_img):
    """Average the features of an image and its horizontal flip, then L2-normalize."""
    model.eval()
    feat, _ = model(lr_img)
    feat_flip, _ = model(torch.flip(lr_img, dims=[3]))
    return F.normalize((feat + feat_flip) / 2.0, p=2, dim=1)


def re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3):
    """
    Args:
        qf, gf: L2-normalized query and gallery features, shapes (Q, D) and (G, D).

    Returns:
        (Q, G) array: (1 - lambda) * Jaccard distance + lambda * Euclidean distance.

    Memory grows with (Q + G)^2.
    """
    query_num = qf.size(0)
    all_num = query_num + gf.size(0)
    feat = torch.cat([qf, gf], dim=0).cpu()
    distmat = torch.cdist(feat, feat).numpy()
    original_dist = distmat[:query_num, query_num:]

    V = np.zeros((all_num, all_num), dtype=np.float32)
    initial_rank = np.argsort(distmat).astype(np.int32)
    k_half = int(np.around(k1 / 2)) + 1

    # k-reciprocal neighbours, expanded and encoded as weighted vectors
    for i in range(all_num):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        k_reciprocal = forward[np.where(backward == i)[0]]
        expansion = k_reciprocal
        for candidate in k_reciprocal:
            cand_forward = initial_rank[candidate, :k_half]
            cand_backward = initial_rank[cand_forward, :k_half]
            cand_reciprocal = cand_forward[np.where(cand_backward == candidate)[0]]
            if len(np.intersect1d(cand_reciprocal, k_reciprocal)) > 2 / 3 * len(cand_reciprocal):
                expansion = np.append(expansion, cand_reciprocal)
        expansion = np.unique(expansion)
        weight = np.exp(-distmat[i, expansion])
        V[i, expansion] = weight / np.sum(weight)

    # Local query expansion
    if k2 != 1:
        V = np.stack([np.mean(V[initial_rank[i, :k2], :], axis=0) for i in range(all_num)])

    # Jaccard distance
    inv_index = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard_dist = np.zeros((query_num, all_num), dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros(all_num, dtype=np.float32)
        for ind in np.where(V[i, :] != 0)[0]:
            images = inv_index[ind]
            temp_min[images] += np.minimum(V[i, ind], V[images, ind])
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)

    return jaccard_dist[:, query_num:] * (1 - lambda_value) + original_dist * lambda_value
