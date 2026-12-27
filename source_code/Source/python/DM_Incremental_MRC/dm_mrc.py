"""
PHẦN 1: DM-MRC (Dynamic Multi-objective MRC)
Triển khai theo đặc tả DM-MRC (A) trên nền 523_optimized:
  - 4 tiêu chí động: S(i), N(i), F(i), E(i)
  - 2 biến thể chọn victim item: DM-MRC-Score và DM-MRC-Pareto
  - Hỗ trợ đầy đủ các biến thể ablation V1..V4 (Dynamic Icount, Static Multi-objective,
    DM-MRC-Score, DM-MRC-Pareto) và chiến lược F(i) (static / batch).
"""

from collections import defaultdict
import time

from mrc_core import (
    calculate_Icount_MRC_MIN,
    compute_Rcount_single,
    compute_supports,
    count_1item_support,
    mine_frequent_itemsets_eclat,
    precompute_rare_counts,
    select_victim_transaction,
    validate_inputs,
)


def normalize(values):
    """Chuẩn hóa min-max về [0, 1] trên tập ứng viên C."""
    if len(values) <= 1:
        return {k: 0.0 for k in values}
    lo = min(values.values())
    hi = max(values.values())
    if hi == lo:
        return {k: 0.0 for k in values}
    span = hi - lo
    return {k: (v - lo) / span for k, v in values.items()}


def _build_item_tids(database):
    """Xây ánh xạ 1-item -> tập index giao dịch chứa item đó (dùng để khởi tạo nhanh index_table)."""
    item_tids = defaultdict(set)
    for idx, trans in enumerate(database):
        for it in trans:
            item_tids[it].add(idx)
    return item_tids


def _build_index_from_tids(itemsets, item_tids):
    """Xây index_table (set) và supports cho danh sách itemset bất kỳ bằng giao TID-set."""
    index_table = {}
    supports = {}
    for itemset in itemsets:
        key = tuple(itemset)
        if not itemset:
            index_table[key] = set()
            supports[key] = 0
            continue
        sets = [item_tids.get(it, set()) for it in itemset]
        # Giao theo thứ tự tập nhỏ nhất trước để tối ưu tốc độ
        sets.sort(key=len)
        matched = sets[0].copy()
        for s in sets[1:]:
            matched &= s
            if not matched:
                break
        index_table[key] = matched
        supports[key] = len(matched)
    return index_table, supports


def compute_f_counts(frequent_itemsets):
    """Tính F(i) = số frequent itemset chứa item i."""
    f_counts = defaultdict(int)
    for fi in frequent_itemsets:
        for it in fi:
            f_counts[it] += 1
    return f_counts


def init_criteria(
    database,
    unique_ris,
    unique_sris,
    unique_nsris,
    delta,
    frequent_itemsets=None,
    fi_min_freq=0.5,
):
    """
    Khởi tạo 4 tiêu chí (S, N, F, E) cùng các cấu trúc phụ trợ cho cập nhật động:
      - S[i]: số SRI đang còn sup >= delta chứa i
      - N[i]: số NSRI đang còn sup >= delta chứa i
      - F[i]: số frequent itemset chứa i
      - E[i]: support 1-item của i trong database
    """
    item_tids = _build_item_tids(database)
    sri_index, sri_supports = _build_index_from_tids(unique_sris, item_tids)
    nsri_index, nsri_supports = _build_index_from_tids(unique_nsris, item_tids)

    S = defaultdict(int)
    item_to_sris = defaultdict(list)
    for sri_key, sup in sri_supports.items():
        for it in sri_key:
            item_to_sris[it].append(sri_key)
            if sup >= delta:
                S[it] += 1

    N = defaultdict(int)
    item_to_nsris = defaultdict(list)
    for nsri_key, sup in nsri_supports.items():
        for it in nsri_key:
            item_to_nsris[it].append(nsri_key)
            if sup >= delta:
                N[it] += 1

    if frequent_itemsets is None:
        frequent_itemsets = mine_frequent_itemsets_eclat(database, fi_min_freq)
    F = compute_f_counts(frequent_itemsets)
    E = count_1item_support(database)

    return {
        "S": S,
        "N": N,
        "F": F,
        "E": E,
        "sri_index": sri_index,
        "sri_supports": sri_supports,
        "nsri_index": nsri_index,
        "nsri_supports": nsri_supports,
        "item_to_sris": item_to_sris,
        "item_to_nsris": item_to_nsris,
        "frequent_itemsets": frequent_itemsets,
    }


def select_score(candidates, S, N, F, E, alpha=1.0, beta=1.0, gamma=1.0, lam=1.0, icount=None):
    """
    Chọn victim item theo hàm điểm có trọng số:
        Score(i) = alpha*N_hat(i) + beta*F_hat(i) + gamma*E_hat(i) - lam*S_hat(i)
    Trả về argmin Score(i) (tie-break theo Icount nhỏ nhất, rồi thứ tự từ điển).
    """
    if len(candidates) == 1:
        return candidates[0]

    s_hat = normalize({it: float(S.get(it, 0)) for it in candidates})
    n_hat = normalize({it: float(N.get(it, 0)) for it in candidates})
    f_hat = normalize({it: float(F.get(it, 0)) for it in candidates})
    e_hat = normalize({it: float(E.get(it, 0)) for it in candidates})

    def _key(it):
        score = alpha * n_hat[it] + beta * f_hat[it] + gamma * e_hat[it] - lam * s_hat[it]
        ic = icount.get(it, 0) if icount is not None else 0
        return (score, ic, it)

    return min(candidates, key=_key)


def pareto_frontier(candidates, S, N, F, E):
    """
    Tìm tập các item không bị trội (Pareto frontier) với mục tiêu:
    tối thiểu hóa N, F, E và tối đa hóa S.
    """
    frontier = []
    for i in candidates:
        ni, fi, ei, si = N.get(i, 0), F.get(i, 0), E.get(i, 0), S.get(i, 0)
        dominated = False
        for j in candidates:
            if i == j:
                continue
            nj, fj, ej, sj = N.get(j, 0), F.get(j, 0), E.get(j, 0), S.get(j, 0)
            if (
                nj <= ni and fj <= fi and ej <= ei and sj >= si
                and (nj < ni or fj < fi or ej < ei or sj > si)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def select_pareto(candidates, S, N, F, E, icount):
    """Chọn item từ Pareto frontier; nếu > 1 thì tie-break bằng Icount nhỏ nhất."""
    if len(candidates) == 1:
        return candidates[0]
    frontier = pareto_frontier(candidates, S, N, F, E)
    if len(frontier) == 1:
        return frontier[0]
    return min(frontier, key=lambda it: (icount.get(it, 0), it))


def dynamic_update_state(
    item_vic,
    victim_idx,
    delta,
    state,
    icount,
    dynamic_criteria=True,
    dynamic_icount=True,
):
    """
    Cập nhật đồng bộ index_table, supports cho cả SRI & NSRI khi xóa item_vic khỏi giao dịch victim_idx.
    Khi một SRI hoặc NSRI vừa tụt từ >= delta xuống < delta, cập nhật S(i), N(i), Icount(i)
    cho mọi item thuộc tập mục đó (đảm bảo S(i), N(i) luôn đúng là số tập mục đang còn hiệu lực).
    """
    sri_index = state["sri_index"]
    sri_supports = state["sri_supports"]
    nsri_index = state["nsri_index"]
    nsri_supports = state["nsri_supports"]
    S = state["S"]
    N = state["N"]
    E = state["E"]

    if dynamic_criteria:
        E[item_vic] = max(0, E.get(item_vic, 0) - 1)

    for sri_key in state["item_to_sris"].get(item_vic, ()):
        idx_set = sri_index[sri_key]
        if victim_idx in idx_set:
            idx_set.remove(victim_idx)
            prev_sup = sri_supports[sri_key]
            new_sup = prev_sup - 1
            sri_supports[sri_key] = new_sup
            if prev_sup >= delta > new_sup:
                for it in sri_key:
                    if dynamic_criteria:
                        S[it] = max(0, S[it] - 1)
                    if dynamic_icount:
                        icount[it] = max(0, icount.get(it, 0) - 1)

    for nsri_key in state["item_to_nsris"].get(item_vic, ()):
        idx_set = nsri_index[nsri_key]
        if victim_idx in idx_set:
            idx_set.remove(victim_idx)
            prev_sup = nsri_supports[nsri_key]
            new_sup = prev_sup - 1
            nsri_supports[nsri_key] = new_sup
            if prev_sup >= delta > new_sup:
                for it in nsri_key:
                    if dynamic_criteria:
                        N[it] = max(0, N[it] - 1)
                    if dynamic_icount:
                        icount[it] = max(0, icount.get(it, 0) - 1)


def dm_mrc(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    mode="score",
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    fi_min_freq=None,
    f_strategy="static",
    f_batch_k=10,
    dynamic=True,
    dynamic_icount=True,
    frequent_itemsets=None,
):
    """
    Thuật toán DM-MRC (Dynamic Multi-objective MRC).

    Tham số:
      - mode:
          * 'score'        : DM-MRC-Score (V3 nếu dynamic=True; V2 nếu dynamic=False)
          * 'pareto'       : DM-MRC-Pareto (V4 nếu dynamic=True)
          * 'icount_only'  : MRC với Icount động (V1 khi dynamic_icount=True)
      - f_strategy: 'static' (tính F(i) 1 lần) hoặc 'batch' (khai phá lại FI mỗi f_batch_k lần xóa)
      - fi_min_freq: ngưỡng tần suất cho frequent itemsets (mặc định max(delta/|D|, 0.5) nếu chưa truyền,
                     hoặc truyền chính xác ngưỡng n của miền tập hiếm).
    """
    if mode not in ("score", "pareto", "icount_only"):
        raise ValueError(f"mode không hợp lệ: {mode}")
    if f_strategy not in ("static", "batch"):
        raise ValueError(f"f_strategy không hợp lệ: {f_strategy}")

    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=True
    )
    rare_sets = [frozenset(r) for r in unique_ris]

    if fi_min_freq is None:
        fi_min_freq = min(1.0, max(delta / len(sanitized_db), 0.5))

    icount = calculate_Icount_MRC_MIN(unique_ris)
    rare_counts = precompute_rare_counts(sanitized_db, rare_sets)

    if mode == "icount_only":
        # V1: chỉ cần sri_index/sri_supports + nsri_index/nsri_supports cho dynamic_icount
        item_tids = _build_item_tids(sanitized_db)
        sri_index, sri_supports = _build_index_from_tids(unique_sris, item_tids)
        nsri_index, nsri_supports = _build_index_from_tids(unique_nsris, item_tids)
        item_to_sris = defaultdict(list)
        for sk in sri_supports:
            for it in sk:
                item_to_sris[it].append(sk)
        item_to_nsris = defaultdict(list)
        for nk in nsri_supports:
            for it in nk:
                item_to_nsris[it].append(nk)
        state = {
            "S": defaultdict(int),
            "N": defaultdict(int),
            "F": defaultdict(int),
            "E": defaultdict(int),
            "sri_index": sri_index,
            "sri_supports": sri_supports,
            "nsri_index": nsri_index,
            "nsri_supports": nsri_supports,
            "item_to_sris": item_to_sris,
            "item_to_nsris": item_to_nsris,
        }
    else:
        state = init_criteria(
            sanitized_db,
            unique_ris,
            unique_sris,
            unique_nsris,
            delta,
            frequent_itemsets=frequent_itemsets,
            fi_min_freq=fi_min_freq,
        )

    sri_index = state["sri_index"]
    sri_supports = state["sri_supports"]
    edits = 0

    for sri in unique_sris:
        sri_key = tuple(sri)
        while sri_supports[sri_key] >= delta:
            candidates_tx = sri_index.get(sri_key)
            if not candidates_tx:
                break

            victim_idx = select_victim_transaction(candidates_tx, rare_counts)
            victim_trans = sanitized_db[victim_idx]
            cand_items = [it for it in sri if it in victim_trans]

            if not cand_items:
                candidates_tx.remove(victim_idx)
                sri_supports[sri_key] = len(candidates_tx)
                continue

            if mode == "score":
                item_vic = select_score(
                    cand_items,
                    state["S"],
                    state["N"],
                    state["F"],
                    state["E"],
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    lam=lam,
                    icount=icount,
                )
            elif mode == "pareto":
                item_vic = select_pareto(
                    cand_items,
                    state["S"],
                    state["N"],
                    state["F"],
                    state["E"],
                    icount=icount,
                )
            else:  # icount_only
                item_vic = min(cand_items, key=lambda it: (icount.get(it, 0), it))

            victim_trans.remove(item_vic)
            edits += 1
            rare_counts[victim_idx] = compute_Rcount_single(victim_trans, rare_sets)

            dynamic_update_state(
                item_vic,
                victim_idx,
                delta,
                state,
                icount,
                dynamic_criteria=dynamic and (mode != "icount_only"),
                dynamic_icount=dynamic_icount if mode == "icount_only" else dynamic,
            )

            if dynamic and mode != "icount_only" and f_strategy == "batch" and edits % f_batch_k == 0:
                fi = mine_frequent_itemsets_eclat(sanitized_db, fi_min_freq)
                state["F"] = compute_f_counts(fi)

    return sanitized_db


def dm_mrc_score(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    fi_min_freq=None,
    f_strategy="static",
    f_batch_k=10,
    frequent_itemsets=None,
):
    """Wrapper tiện dụng cho DM-MRC-Score (V3)."""
    return dm_mrc(
        database,
        rare_itemsets,
        sensitive_rare_itemsets,
        delta,
        mode="score",
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lam=lam,
        fi_min_freq=fi_min_freq,
        f_strategy=f_strategy,
        f_batch_k=f_batch_k,
        dynamic=True,
        frequent_itemsets=frequent_itemsets,
    )


def dm_mrc_pareto(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    fi_min_freq=None,
    f_strategy="static",
    f_batch_k=10,
    frequent_itemsets=None,
):
    """Wrapper tiện dụng cho DM-MRC-Pareto (V4)."""
    return dm_mrc(
        database,
        rare_itemsets,
        sensitive_rare_itemsets,
        delta,
        mode="pareto",
        fi_min_freq=fi_min_freq,
        f_strategy=f_strategy,
        f_batch_k=f_batch_k,
        dynamic=True,
        frequent_itemsets=frequent_itemsets,
    )
