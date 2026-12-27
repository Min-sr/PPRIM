"""
PHẦN 1 (v2): DM-MRC v2 — thay F(i) bằng F_border(i) trong miền hiếm [m, n)
Cải tiến chính so với v1:
  - Loại bỏ việc dùng FI (>= n) gây sai lệch bảo toàn NSRI;
  - Dùng F_border(i): số tập mục thuộc miền hiếm [m, n) đang còn hiệu lực (sup >= delta)
    chứa item i (mặc định tính trên NSRI active; có tùy chọn 'near_delta' đếm các NSRI
    sát ngưỡng delta có nguy cơ bị mất cao nhất).
  - Hỗ trợ precomputed_base để grid search 108 tổ hợp trọng số nhanh và tái lập.
"""

from collections import defaultdict
import heapq

from mrc_core_v2 import (
    calculate_Icount_MRC_MIN,
    compute_F_border,
    compute_Rcount_single,
    count_1item_support,
    precompute_rare_counts,
    select_victim_transaction,
    validate_inputs,
)


def normalize_v2(values):
    """Chuẩn hóa min-max về [0, 1] trên tập ứng viên C."""
    if len(values) <= 1:
        return {k: 0.0 for k in values}
    lo = min(values.values())
    hi = max(values.values())
    if hi == lo:
        return {k: 0.0 for k in values}
    span = hi - lo
    return {k: (v - lo) / span for k, v in values.items()}


def _build_item_tids_v2(database):
    item_tids = defaultdict(set)
    for idx, trans in enumerate(database):
        for it in trans:
            item_tids[it].add(idx)
    return item_tids


def _build_index_from_tids_v2(itemsets, item_tids):
    index_table = {}
    supports = {}
    for itemset in itemsets:
        key = tuple(itemset)
        if not itemset:
            index_table[key] = set()
            supports[key] = 0
            continue
        sets = [item_tids.get(it, set()) for it in itemset]
        sets.sort(key=len)
        matched = sets[0].copy()
        for s in sets[1:]:
            matched &= s
            if not matched:
                break
        index_table[key] = matched
        supports[key] = len(matched)
    return index_table, supports


def init_criteria_v2(
    database,
    unique_ris,
    unique_sris,
    unique_nsris,
    delta,
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
):
    """
    Khởi tạo 4 tiêu chí (S, N, F_border, E) trong DM-MRC v2:
      - S[i]: số SRI đang còn sup >= delta chứa i
      - N[i]: số NSRI đang còn sup >= delta chứa i
      - F_border[i]:
          * 'rare_active': số NSRI (+ SRI nếu cộng gộp) đang còn sup >= delta trong [m, n)
          * 'near_delta' : số NSRI sát ngưỡng delta (delta <= sup < delta*(1+margin)) chứa i
      - E[i]: support 1-item của i trong database
    """
    item_tids = _build_item_tids_v2(database)
    sri_index, sri_supports = _build_index_from_tids_v2(unique_sris, item_tids)
    nsri_index, nsri_supports = _build_index_from_tids_v2(unique_nsris, item_tids)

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

    if f_border_mode == "rare_active":
        F_border = compute_F_border(
            unique_nsris, nsri_supports, delta,
            unique_sris=unique_sris, sri_supports=sri_supports, include_active_sri=False,
        )
    elif f_border_mode == "rare_active_all":
        F_border = compute_F_border(
            unique_nsris, nsri_supports, delta,
            unique_sris=unique_sris, sri_supports=sri_supports, include_active_sri=True,
        )
    elif f_border_mode == "near_delta":
        upper_near = delta * (1.0 + border_margin_ratio)
        F_border = defaultdict(int)
        for nk, sup in nsri_supports.items():
            if delta <= sup < upper_near:
                for it in nk:
                    F_border[it] += 1
    else:
        raise ValueError(f"f_border_mode không hợp lệ: {f_border_mode}")

    E = count_1item_support(database)

    return {
        "S": S,
        "N": N,
        "F_border": F_border,
        "E": E,
        "sri_index": sri_index,
        "sri_supports": sri_supports,
        "nsri_index": nsri_index,
        "nsri_supports": nsri_supports,
        "item_to_sris": item_to_sris,
        "item_to_nsris": item_to_nsris,
        "f_border_mode": f_border_mode,
        "border_margin_ratio": border_margin_ratio,
    }


def clone_dm_precomputed_v2(sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state):
    """Tạo bản sao nông cho db (kết hợp copy-on-write khi xóa) để grid search 108 tổ hợp nhanh ~20x."""
    return {
        "db": list(sanitized_db),
        "cow": True,
        "ris": unique_ris,
        "sris": unique_sris,
        "nsris": unique_nsris,
        "rare_counts": rare_counts.copy(),
        "icount": icount.copy(),
        "state": {
            "S": state["S"].copy(),
            "N": state["N"].copy(),
            "F_border": state["F_border"].copy(),
            "E": state["E"].copy(),
            "sri_index": {k: v.copy() for k, v in state["sri_index"].items()},
            "sri_supports": state["sri_supports"].copy(),
            "nsri_index": {k: v.copy() for k, v in state["nsri_index"].items()},
            "nsri_supports": state["nsri_supports"].copy(),
            "item_to_sris": state["item_to_sris"],
            "item_to_nsris": state["item_to_nsris"],
            "f_border_mode": state["f_border_mode"],
            "border_margin_ratio": state["border_margin_ratio"],
        },
    }


def select_score_v2(candidates, S, N, F_border, E, alpha=1.0, beta=1.0, gamma=1.0, lam=1.0, icount=None):
    """
    Chọn victim item theo hàm điểm có trọng số dùng F_border:
        Score(i) = alpha*N_hat(i) + beta*F_border_hat(i) + gamma*E_hat(i) - lam*S_hat(i)
    """
    if len(candidates) == 1:
        return candidates[0]

    s_hat = normalize_v2({it: float(S.get(it, 0)) for it in candidates})
    n_hat = normalize_v2({it: float(N.get(it, 0)) for it in candidates})
    f_hat = normalize_v2({it: float(F_border.get(it, 0)) for it in candidates})
    e_hat = normalize_v2({it: float(E.get(it, 0)) for it in candidates})

    def _key(it):
        score = alpha * n_hat[it] + beta * f_hat[it] + gamma * e_hat[it] - lam * s_hat[it]
        ic = icount.get(it, 0) if icount is not None else 0
        return (score, ic, it)

    return min(candidates, key=_key)


def pareto_frontier_v2(candidates, S, N, F_border, E):
    frontier = []
    for i in candidates:
        ni, fi, ei, si = N.get(i, 0), F_border.get(i, 0), E.get(i, 0), S.get(i, 0)
        dominated = False
        for j in candidates:
            if i == j:
                continue
            nj, fj, ej, sj = N.get(j, 0), F_border.get(j, 0), E.get(j, 0), S.get(j, 0)
            if (
                nj <= ni and fj <= fi and ej <= ei and sj >= si
                and (nj < ni or fj < fi or ej < ei or sj > si)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def select_pareto_v2(candidates, S, N, F_border, E, icount):
    if len(candidates) == 1:
        return candidates[0]
    frontier = pareto_frontier_v2(candidates, S, N, F_border, E)
    if len(frontier) == 1:
        return frontier[0]
    return min(frontier, key=lambda it: (icount.get(it, 0), it))


def dynamic_update_state_v2(
    item_vic,
    victim_idx,
    delta,
    state,
    icount,
    dynamic_criteria=True,
    dynamic_icount=True,
):
    """Cập nhật đồng bộ S, N, F_border, E, Icount và các bảng chỉ mục SRI/NSRI."""
    sri_index = state["sri_index"]
    sri_supports = state["sri_supports"]
    nsri_index = state["nsri_index"]
    nsri_supports = state["nsri_supports"]
    S = state["S"]
    N = state["N"]
    F_border = state["F_border"]
    E = state["E"]
    fb_mode = state["f_border_mode"]
    upper_near = delta * (1.0 + state["border_margin_ratio"])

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
                        if fb_mode == "rare_active_all":
                            F_border[it] = max(0, F_border[it] - 1)
                    if dynamic_icount:
                        icount[it] = max(0, icount.get(it, 0) - 1)

    for nsri_key in state["item_to_nsris"].get(item_vic, ()):
        idx_set = nsri_index[nsri_key]
        if victim_idx in idx_set:
            idx_set.remove(victim_idx)
            prev_sup = nsri_supports[nsri_key]
            new_sup = prev_sup - 1
            nsri_supports[nsri_key] = new_sup
            if dynamic_criteria and fb_mode == "near_delta":
                was_near = delta <= prev_sup < upper_near
                now_near = delta <= new_sup < upper_near
                if not was_near and now_near:
                    for it in nsri_key:
                        F_border[it] += 1
                elif was_near and not now_near:
                    for it in nsri_key:
                        F_border[it] = max(0, F_border[it] - 1)

            if prev_sup >= delta > new_sup:
                for it in nsri_key:
                    if dynamic_criteria:
                        N[it] = max(0, N[it] - 1)
                        if fb_mode in ("rare_active", "rare_active_all"):
                            F_border[it] = max(0, F_border[it] - 1)
                    if dynamic_icount:
                        icount[it] = max(0, icount.get(it, 0) - 1)


def prepare_dm_mrc_v2(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
):
    """Tiền xử lý 1 lần để có thể chạy nhiều cấu hình trọng số liên tiếp (grid search)."""
    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=True
    )
    rare_sets = [frozenset(r) for r in unique_ris]
    icount = calculate_Icount_MRC_MIN(unique_ris)
    rare_counts = precompute_rare_counts(sanitized_db, rare_sets)
    state = init_criteria_v2(
        sanitized_db,
        unique_ris,
        unique_sris,
        unique_nsris,
        delta,
        f_border_mode=f_border_mode,
        border_margin_ratio=border_margin_ratio,
    )
    return sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state


def run_dm_mrc_from_prepared_v2(
    prepared_bundle,
    delta,
    mode="score",
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    dynamic=True,
):
    sanitized_db = prepared_bundle["db"]
    unique_ris = prepared_bundle["ris"]
    unique_sris = prepared_bundle["sris"]
    rare_counts = prepared_bundle["rare_counts"]
    icount = prepared_bundle["icount"]
    state = prepared_bundle["state"]
    rare_sets = [frozenset(r) for r in unique_ris]

    sri_index = state["sri_index"]
    sri_supports = state["sri_supports"]
    use_cow = prepared_bundle.get("cow", False)
    copied_indices = set()

    # Lazy min-heap cho mỗi SRI để tìm argmin (rare_counts[idx], idx) trong O(log N)
    # mà vẫn giữ chính xác 100% thứ tự lựa chọn như min(candidates_tx).
    sri_heaps = {}
    for sri in unique_sris:
        sk = tuple(sri)
        h = [(rare_counts[idx], idx) for idx in sri_index.get(sk, ())]
        heapq.heapify(h)
        sri_heaps[sk] = h

    for sri in unique_sris:
        sri_key = tuple(sri)
        heap = sri_heaps[sri_key]
        while sri_supports[sri_key] >= delta:
            candidates_tx = sri_index.get(sri_key)
            if not candidates_tx:
                break

            victim_idx = None
            while heap:
                rc_val, cand_idx = heapq.heappop(heap)
                if cand_idx in candidates_tx and rc_val == rare_counts[cand_idx]:
                    victim_idx = cand_idx
                    break
            if victim_idx is None:
                victim_idx = select_victim_transaction(candidates_tx, rare_counts)

            victim_trans = sanitized_db[victim_idx]
            cand_items = [it for it in sri if it in victim_trans]

            if not cand_items:
                candidates_tx.remove(victim_idx)
                sri_supports[sri_key] = len(candidates_tx)
                continue

            if mode == "score":
                item_vic = select_score_v2(
                    cand_items,
                    state["S"],
                    state["N"],
                    state["F_border"],
                    state["E"],
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    lam=lam,
                    icount=icount,
                )
            elif mode == "pareto":
                item_vic = select_pareto_v2(
                    cand_items,
                    state["S"],
                    state["N"],
                    state["F_border"],
                    state["E"],
                    icount=icount,
                )
            else:
                raise ValueError(f"mode không hợp lệ: {mode}")

            if use_cow and victim_idx not in copied_indices:
                victim_trans = victim_trans.copy()
                sanitized_db[victim_idx] = victim_trans
                copied_indices.add(victim_idx)

            victim_trans.remove(item_vic)
            new_rc = compute_Rcount_single(victim_trans, rare_sets)
            rare_counts[victim_idx] = new_rc

            dynamic_update_state_v2(
                item_vic,
                victim_idx,
                delta,
                state,
                icount,
                dynamic_criteria=dynamic,
                dynamic_icount=dynamic,
            )

            # Đẩy Rcount mới của victim_idx vào heap của các SRI còn lại vẫn chứa victim_idx
            for sk, idx_set in sri_index.items():
                if victim_idx in idx_set:
                    heapq.heappush(sri_heaps[sk], (new_rc, victim_idx))

    return sanitized_db


def dm_mrc_v2(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    mode="score",
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
    dynamic=True,
):
    """Thuật toán DM-MRC v2 (dùng F_border thay cho F)."""
    sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state = prepare_dm_mrc_v2(
        database,
        rare_itemsets,
        sensitive_rare_itemsets,
        delta,
        f_border_mode=f_border_mode,
        border_margin_ratio=border_margin_ratio,
    )
    return run_dm_mrc_from_prepared_v2(
        {
            "db": sanitized_db,
            "ris": unique_ris,
            "sris": unique_sris,
            "nsris": unique_nsris,
            "rare_counts": rare_counts,
            "icount": icount,
            "state": state,
        },
        delta=delta,
        mode=mode,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lam=lam,
        dynamic=dynamic,
    )


def dm_mrc_score_v2(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
):
    return dm_mrc_v2(
        database,
        rare_itemsets,
        sensitive_rare_itemsets,
        delta,
        mode="score",
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lam=lam,
        f_border_mode=f_border_mode,
        border_margin_ratio=border_margin_ratio,
        dynamic=True,
    )


def dm_mrc_pareto_v2(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
):
    return dm_mrc_v2(
        database,
        rare_itemsets,
        sensitive_rare_itemsets,
        delta,
        mode="pareto",
        f_border_mode=f_border_mode,
        border_margin_ratio=border_margin_ratio,
        dynamic=True,
    )
