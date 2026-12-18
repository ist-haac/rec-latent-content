# encoding: utf-8
# @email: enoche.chow@gmail.com
"""
############################
"""

from logging import getLogger

import numpy as np

# =================================================================================================
# =================================================================================================
#
#
#                                       ACCURACY METRICS
#
#
# =================================================================================================
# =================================================================================================

def recall_(pos_index, pos_len):    
    rec_ret = np.cumsum(pos_index, axis=1) / pos_len.reshape(-1, 1)    
    return rec_ret


def ndcg_(pos_index, pos_len):
    r"""NDCG_ (also known as normalized discounted cumulative gain) is a measure of ranking quality.
    Through normalizing the score, users and their recommendation list results in the whole test set can be evaluated.
    .. _NDCG: https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG

    .. math::
        \begin{gather}
            \mathrm {DCG@K}=\sum_{i=1}^{K} \frac{2^{rel_i}-1}{\log_{2}{(i+1)}}\\
            \mathrm {IDCG@K}=\sum_{i=1}^{K}\frac{1}{\log_{2}{(i+1)}}\\
            \mathrm {NDCG_u@K}=\frac{DCG_u@K}{IDCG_u@K}\\
            \mathrm {NDCG@K}=\frac{\sum \nolimits_{u \in u^{te}NDCG_u@K}}{|u^{te}|}
        \end{gather}

    :math:`K` stands for recommending :math:`K` items.
    And the :math:`rel_i` is the relevance of the item in position :math:`i` in the recommendation list.
    :math:`2^{rel_i}` equals to 1 if the item hits otherwise 0.
    :math:`U^{te}` is for all users in the test set.
    """
    len_rank = np.full_like(pos_len, pos_index.shape[1])
    idcg_len = np.where(pos_len > len_rank, len_rank, pos_len)

    iranks = np.zeros_like(pos_index, dtype=np.float64)
    iranks[:, :] = np.arange(1, pos_index.shape[1] + 1)
    idcg = np.cumsum(1.0 / np.log2(iranks + 1), axis=1)
    for row, idx in enumerate(idcg_len):
        idcg[row, idx:] = idcg[row, idx - 1]

    ranks = np.zeros_like(pos_index, dtype=np.float64)
    ranks[:, :] = np.arange(1, pos_index.shape[1] + 1)
    dcg = 1.0 / np.log2(ranks + 1)
    dcg = np.cumsum(np.where(pos_index, dcg, 0), axis=1)

    result = dcg / idcg
    
    return result


def map_(pos_index, pos_len):
    r"""MAP_ (also known as Mean Average Precision) The MAP is meant to calculate Avg. Precision for the relevant items.
    Note:
        In this case the normalization factor used is :math:`\frac{1}{\min (m,N)}`, which prevents your AP score from
        being unfairly suppressed when your number of recommendations couldn't possibly capture all the correct ones.

    .. _map: http://sdsawtelle.github.io/blog/output/mean-average-precision-MAP-for-recommender-systems.html#MAP-for-Recommender-Algorithms

    .. math::
        \begin{align*}
        \mathrm{AP@N} &= \frac{1}{\mathrm{min}(m,N)}\sum_{k=1}^N P(k) \cdot rel(k) \\
        \mathrm{MAP@N}& = \frac{1}{|U|}\sum_{u=1}^{|U|}(\mathrm{AP@N})_u
        \end{align*}
    """
    pre = pos_index.cumsum(axis=1) / np.arange(1, pos_index.shape[1] + 1)
    sum_pre = np.cumsum(pre * pos_index.astype(np.float64), axis=1)
    len_rank = np.full_like(pos_len, pos_index.shape[1])
    actual_len = np.where(pos_len > len_rank, len_rank, pos_len)
    result = np.zeros_like(pos_index, dtype=np.float64)
    for row, lens in enumerate(actual_len):
        ranges = np.arange(1, pos_index.shape[1]+1)
        ranges[lens:] = ranges[lens - 1]
        result[row] = sum_pre[row] / ranges
    
    return result


def precision_(pos_index, pos_len):
    r"""Precision_ (also called positive predictive value) is the fraction of
    relevant instances among the retrieved instances
    .. _precision: https://en.wikipedia.org/wiki/Precision_and_recall#Precision

    .. math::
        \mathrm {Precision@K} = \frac{|Rel_u \cap Rec_u|}{Rec_u}

    :math:`Rel_u` is the set of items relavent to user :math:`U`,
    :math:`Rec_u` is the top K items recommended to users.
    We obtain the result by calculating the average :math:`Precision@K` of each user.
    """
    rec_ret = pos_index.cumsum(axis=1) / np.arange(1, pos_index.shape[1] + 1)
    
    return rec_ret

######!
def hr_(pos_index, pos_len):
    r"""HR_ (also known as Hit Rate or Hit Ratio) measures the fraction of users 
    for whom at least one relevant item appears in the top-K recommendations.
    
    .. _HR: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Hit_rate

    .. math::
        \mathrm {HR@K} = \frac{|\{u \in U^{te} | |Rel_u \cap Rec_u| > 0\}|}{|U^{te}|}

    :math:`Rel_u` is the set of items relevant to user :math:`u`,
    :math:`Rec_u` is the top K items recommended to user :math:`u`.
    :math:`U^{te}` is the set of all users in the test set.
    
    For each K, we calculate the fraction of users who have at least one hit 
    in their top-K recommendations.
    """
    # For each user, check if they have at least one hit up to position K
    # np.cumsum gives us cumulative hits, any value > 0 means at least one hit
    has_hit = np.cumsum(pos_index, axis=1) > 0
    # Average across users to get hit rate at each K
    
    return has_hit.astype(float)


# =================================================================================================
# =================================================================================================
#
#
#                                       BEYOND ACCURACY METRICS
#
#
# =================================================================================================
# =================================================================================================

######!
def epc_(topk_index, pos_index, item_popularity_counts, num_users):
    r"""Expected Popularity Complement (EPC) - Per-User Version

    This is the per-user version that returns individual EPC scores for each user,
    suitable for statistical significance testing (paired t-tests, Wilcoxon).

    EPC measures the novelty of relevant recommendations with position discounting.
    Higher values indicate more novel relevant recommendations.

    Reference: https://dl.acm.org/doi/pdf/10.1145/2043932.2043955

    .. math::
        \mathrm{EPC_u@K} = \frac{\sum_{k=1}^{K} rel(u,i_k) \cdot disc(k) \cdot nov(i_k)}{\sum_{k=1}^{K} disc(k)}

        Where:
        - rel(u,i_k) — relevance of item i at position k for user u (1 if hit, 0 otherwise)
        - disc(k) = 1/log2(k+1) — logarithmic position discount, k is 1-indexed position
        - nov(i_k) = 1 - (popularity(i_k) / num_users_train) — item novelty

    Args:
        topk_index: numpy array of shape (num_users, K) with recommended item IDs
        pos_index: numpy array of shape (num_users, K) with binary relevance (1=hit, 0=miss)
        item_popularity_counts: dict mapping item_id -> count (number of interactions in training)
        num_users: total number of users in the training set (for novelty normalization)

    Returns:
        epc_per_user: numpy array of shape (num_users, K) with per-user EPC at each cutoff K

    Note:
        Higher is better - indicates more novel relevant recommendations.
    """
    num_users_test, max_k = topk_index.shape

    # Step 1: Convert item IDs to novelty scores
    novelty_matrix = np.zeros_like(topk_index, dtype=np.float64)
    for i in range(num_users_test):
        for j in range(max_k):
            item_id = topk_index[i, j]
            item_pop = item_popularity_counts.get(item_id, 0)
            novelty_matrix[i, j] = 1.0 - (item_pop / num_users)

    # Step 2: Create position discount matrix
    positions = np.arange(1, max_k + 1)
    discount = 1.0 / np.log2(positions + 1)

    # Step 3: Compute per-user EPC at each cutoff K
    epc_per_user = np.zeros((num_users_test, max_k), dtype=np.float64)

    for k in range(1, max_k + 1):
        # Get relevance, novelty, and discount up to position k
        rel_k = pos_index[:, :k]
        nov_k = novelty_matrix[:, :k]
        disc_k = discount[:k]

        # Compute numerator: sum of (relevance * discount * novelty)
        numerator = np.sum(rel_k * disc_k * nov_k, axis=1)

        # Compute denominator: sum of discounts
        denominator = np.sum(disc_k)

        # EPC for this cutoff
        epc_per_user[:, k-1] = numerator / denominator if denominator > 0 else 0.0

    return epc_per_user


"""Function name and function mapper.
Useful when we have to serialize evaluation metric names
and call the functions based on deserialized names
"""
metrics_user_dict = {
    'ndcg': ndcg_,
    'recall': recall_,
    'precision': precision_,
    'map': map_,
    'hit': hr_,
    'epc': epc_,
}
