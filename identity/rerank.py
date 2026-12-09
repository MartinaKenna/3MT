"""K-reciprocal re-ranking (Zhong et al., "Re-ranking Person Re-identification with
k-reciprocal Encoding", CVPR 2017) for cross-camera retrieval.

Unsupervised, no training: re-orders a gallery for a query by also checking whether
the query is among the gallery candidate's own nearest neighbors (a "reciprocal"
match is stronger evidence than a one-directional nearest neighbor), then blends
that Jaccard-distance signal with the original distance. Standard, well-established
post-processing on top of any embedding, not specific to this project's encoders.
Structure follows the original paper's own public reference implementation closely
(combined query+gallery distance matrix, iterative reciprocal-set expansion,
inverted-index Jaccard), to avoid the subtle correctness bugs a from-scratch
re-derivation is prone to.

At this project's scale (tens of queries/gallery items) the direct computation is
exact, not an approximation; the method's own large-scale approximate variants are
unnecessary here.
"""

import numpy as np


def k_reciprocal_rerank(query_vectors: np.ndarray, gallery_vectors: np.ndarray,
                        k1: int = 20, k2: int = 6, lambda_value: float = .3) -> np.ndarray:
    """Return a (n_query, n_gallery) re-ranked distance matrix (lower = more similar).

    `query_vectors`/`gallery_vectors`: L2-normalized embeddings, one row per item.
    `k1`: neighborhood size for the reciprocal-nearest-neighbor set (paper default 20).
    `k2`: neighbors used for local expansion of each item's k-reciprocal feature (paper default 6).
    `lambda_value`: weight on the original distance in the final blend (paper default .3).
    """
    if not 0 <= lambda_value <= 1:
        raise ValueError('lambda_value must be in [0, 1]')
    query_num, gallery_num = query_vectors.shape[0], gallery_vectors.shape[0]
    all_num = query_num + gallery_num
    all_vectors = np.concatenate([query_vectors, gallery_vectors], axis=0)
    k1, k2 = min(k1, all_num - 1), min(k2, all_num - 1)

    sq_dist = 2 - 2 * (all_vectors @ all_vectors.T)
    np.fill_diagonal(sq_dist, 0.)
    sq_dist = np.clip(sq_dist, 0, None).astype(np.float32)
    column_max = sq_dist.max(axis=0)
    original_dist = (sq_dist / np.where(column_max > 0, column_max, 1)).T

    initial_rank = np.argsort(original_dist, axis=1).astype(np.int32)
    v = np.zeros((all_num, all_num), dtype=np.float32)

    for i in range(all_num):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        reciprocal = forward[np.where(backward == i)[0]]
        expansion = reciprocal
        for candidate in reciprocal:
            half = int(round(k1 / 2.)) + 1
            candidate_forward = initial_rank[candidate, :half]
            candidate_backward = initial_rank[candidate_forward, :half]
            candidate_reciprocal = candidate_forward[np.where(candidate_backward == candidate)[0]]
            if len(np.intersect1d(candidate_reciprocal, reciprocal)) > 2. / 3 * len(candidate_reciprocal):
                expansion = np.append(expansion, candidate_reciprocal)
        expansion = np.unique(expansion)
        weight = np.exp(-original_dist[i, expansion])
        v[i, expansion] = weight / weight.sum()

    if k2 > 1:
        v = np.stack([v[initial_rank[i, :k2]].mean(axis=0) for i in range(all_num)])

    invert_index = [np.where(v[:, j] != 0)[0] for j in range(all_num)]
    jaccard_dist = np.zeros((query_num, all_num), dtype=np.float32)
    for i in range(query_num):
        min_sum = np.zeros(all_num, dtype=np.float32)
        nonzero = np.where(v[i] != 0)[0]
        for j in nonzero:
            carriers = invert_index[j]
            min_sum[carriers] += np.minimum(v[i, j], v[carriers, j])
        jaccard_dist[i] = 1 - min_sum / (2. - min_sum)

    blended = jaccard_dist * (1 - lambda_value) + original_dist[:query_num] * lambda_value
    return blended[:, query_num:]
