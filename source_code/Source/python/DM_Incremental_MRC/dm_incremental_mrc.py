"""
PHẦN 3: DM-Incremental-MRC (Tích hợp DM-MRC (A) + Incremental MRC (S))
Kết hợp:
  - Cơ chế cập nhật cục bộ theo ΔD + TID-set từ Incremental MRC (S)
  - Chiến lược chọn victim item đa tiêu chí động (Score hoặc Pareto) từ DM-MRC (A)
"""

from collections import defaultdict

from dm_mrc import (
    _build_index_from_tids,
    _build_item_tids,
    compute_f_counts,
    dynamic_update_state,
    init_criteria,
    select_pareto,
    select_score,
)
from incremental_mrc import _diff_databases
from mrc_core import (
    calculate_Icount_MRC_MIN,
    compute_Rcount_single,
    count_1item_support,
    mine_frequent_itemsets_eclat,
    mine_rare_itemsets_apriori,
    precompute_rare_counts,
    select_victim_transaction,
    validate_inputs,
)


class DMIncrementalState:
    """Lưu trạng thái tích hợp DM-MRC + Incremental MRC."""

    def __init__(
        self,
        orig_db,
        sanitized_db,
        ris,
        sris,
        nsris,
        rare_counts,
        icount,
        criteria_state,
        delta,
        mode="score",
        alpha=1.0,
        beta=1.0,
        gamma=1.0,
        lam=1.0,
        fi_min_freq=0.5,
        f_strategy="static",
        f_batch_k=10,
        min_freq=None,
        max_freq=None,
    ):
        self.orig_db = orig_db
        self.sanitized_db = sanitized_db
        self.ris = ris
        self.rare_sets = [frozenset(r) for r in ris]
        self.sris = sris
        self.nsris = nsris
        self.rare_counts = rare_counts
        self.icount = icount
        self.criteria = criteria_state  # chứa S, N, F, E, sri_index, sri_supports, nsri_index, ...
        self.delta = delta
        self.mode = mode
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.fi_min_freq = fi_min_freq
        self.f_strategy = f_strategy
        self.f_batch_k = f_batch_k
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.active_count = sum(1 for t in orig_db if len(t) > 0)
        self.total_edits = 0

    def get_active_orig_db(self):
        return [t for t in self.orig_db if len(t) > 0]

    def get_active_sanitized_db(self):
        return [t for idx, t in enumerate(self.sanitized_db) if len(self.orig_db[idx]) > 0]


def _run_dm_local_on_sris(state, target_sris):
    sri_index = state.criteria["sri_index"]
    sri_supports = state.criteria["sri_supports"]
    edits = 0

    for sri in target_sris:
        sk = tuple(sri)
        while sri_supports[sk] >= state.delta:
            candidates_tx = sri_index.get(sk)
            if not candidates_tx:
                break

            victim_idx = select_victim_transaction(candidates_tx, state.rare_counts)
            victim_trans = state.sanitized_db[victim_idx]
            cand_items = [it for it in sri if it in victim_trans]

            if not cand_items:
                candidates_tx.remove(victim_idx)
                sri_supports[sk] = len(candidates_tx)
                continue

            if state.mode == "score":
                item_vic = select_score(
                    cand_items,
                    state.criteria["S"],
                    state.criteria["N"],
                    state.criteria["F"],
                    state.criteria["E"],
                    alpha=state.alpha,
                    beta=state.beta,
                    gamma=state.gamma,
                    lam=state.lam,
                    icount=state.icount,
                )
            else:
                item_vic = select_pareto(
                    cand_items,
                    state.criteria["S"],
                    state.criteria["N"],
                    state.criteria["F"],
                    state.criteria["E"],
                    icount=state.icount,
                )

            victim_trans.remove(item_vic)
            edits += 1
            state.total_edits += 1
            state.rare_counts[victim_idx] = compute_Rcount_single(victim_trans, state.rare_sets)

            dynamic_update_state(
                item_vic,
                victim_idx,
                state.delta,
                state.criteria,
                state.icount,
                dynamic_criteria=True,
                dynamic_icount=True,
            )

            if state.f_strategy == "batch" and state.total_edits % state.f_batch_k == 0:
                fi = mine_frequent_itemsets_eclat(state.get_active_sanitized_db(), state.fi_min_freq)
                state.criteria["F"] = compute_f_counts(fi)

    return edits


def init_dm_incremental_state(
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
    min_freq=None,
    max_freq=None,
    frequent_itemsets=None,
    strict_validation=True,
):
    if mode not in ("score", "pareto"):
        raise ValueError(f"mode không hợp lệ: {mode}")

    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )
    orig_db = [t.copy() for t in sanitized_db]

    if fi_min_freq is None:
        if max_freq is not None:
            fi_min_freq = max_freq
        else:
            fi_min_freq = min(1.0, max(delta / len(sanitized_db), 0.5))

    icount = calculate_Icount_MRC_MIN(unique_ris)
    rare_counts = precompute_rare_counts(sanitized_db, unique_ris)
    criteria_state = init_criteria(
        sanitized_db,
        unique_ris,
        unique_sris,
        unique_nsris,
        delta,
        frequent_itemsets=frequent_itemsets,
        fi_min_freq=fi_min_freq,
    )

    state = DMIncrementalState(
        orig_db=orig_db,
        sanitized_db=sanitized_db,
        ris=unique_ris,
        sris=unique_sris,
        nsris=unique_nsris,
        rare_counts=rare_counts,
        icount=icount,
        criteria_state=criteria_state,
        delta=delta,
        mode=mode,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lam=lam,
        fi_min_freq=fi_min_freq,
        f_strategy=f_strategy,
        f_batch_k=f_batch_k,
        min_freq=min_freq,
        max_freq=max_freq,
    )
    affected = [sri for sri in state.sris if state.criteria["sri_supports"][tuple(sri)] >= state.delta]
    _run_dm_local_on_sris(state, affected)
    return state, state.get_active_sanitized_db()


def _recompute_sn_from_supports(criteria, delta):
    S = defaultdict(int)
    for sk, sup in criteria["sri_supports"].items():
        if sup >= delta:
            for it in sk:
                S[it] += 1
    N = defaultdict(int)
    for nk, sup in criteria["nsri_supports"].items():
        if sup >= delta:
            for it in nk:
                N[it] += 1
    criteria["S"] = S
    criteria["N"] = N


def apply_delta_dm_mrc(
    state,
    inserted_txs=(),
    deleted_indices=(),
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
):
    """Cập nhật gia tăng tích hợp DM-MRC khi thêm/xóa giao dịch."""
    old_delta = state.delta
    if delta_new is not None:
        state.delta = delta_new

    if not inserted_txs and not deleted_indices and state.delta == old_delta:
        return state, state.get_active_sanitized_db(), {"affected_sris": 0, "edits": 0, "remined": False}

    old_active = max(1, state.active_count)
    c = state.criteria

    # 1. Xử lý giao dịch bị xóa
    for idx in deleted_indices:
        if idx < 0 or idx >= len(state.sanitized_db):
            continue
        tx_san = state.sanitized_db[idx]
        if tx_san:
            tx_set = set(tx_san)
            for it in tx_set:
                c["E"][it] = max(0, c["E"].get(it, 0) - 1)
                for sk in c["item_to_sris"].get(it, ()):
                    if idx in c["sri_index"][sk]:
                        c["sri_index"][sk].remove(idx)
                        c["sri_supports"][sk] -= 1
                for nk in c["item_to_nsris"].get(it, ()):
                    if idx in c["nsri_index"][nk]:
                        c["nsri_index"][nk].remove(idx)
                        c["nsri_supports"][nk] -= 1
        if state.orig_db[idx]:
            state.active_count -= 1
        state.orig_db[idx] = []
        state.sanitized_db[idx] = []
        state.rare_counts[idx] = 0.0

    # 2. Xử lý giao dịch mới thêm
    new_indices = []
    for raw_tx in inserted_txs:
        tx = list(dict.fromkeys(raw_tx))
        if not tx:
            continue
        new_idx = len(state.sanitized_db)
        state.orig_db.append(tx.copy())
        state.sanitized_db.append(tx.copy())
        state.active_count += 1
        new_indices.append(new_idx)

        tx_set = set(tx)
        seen_sk = set()
        seen_nk = set()
        for it in tx_set:
            c["E"][it] += 1
            for sk in c["item_to_sris"].get(it, ()):
                if sk not in seen_sk:
                    seen_sk.add(sk)
                    if set(sk).issubset(tx_set):
                        c["sri_index"][sk].add(new_idx)
                        c["sri_supports"][sk] += 1
            for nk in c["item_to_nsris"].get(it, ()):
                if nk not in seen_nk:
                    seen_nk.add(nk)
                    if set(nk).issubset(tx_set):
                        c["nsri_index"][nk].add(new_idx)
                        c["nsri_supports"][nk] += 1

    # 3. Cập nhật RIs / Rcount / F / S / N
    change_ratio = (len(deleted_indices) + len(new_indices)) / old_active
    remined = False
    should_remine = (
        state.min_freq is not None
        and state.max_freq is not None
        and (
            ri_strategy == "remine"
            or (ri_strategy == "hybrid" and change_ratio > remining_threshold)
        )
    )

    if should_remine:
        remined = True
        active_orig = state.get_active_orig_db()
        new_ri_sups = mine_rare_itemsets_apriori(active_orig, state.min_freq, state.max_freq)
        state.ris = [sorted(r) for r in new_ri_sups.keys()]
        state.rare_sets = [frozenset(r) for r in state.ris]
        sri_fsets = {frozenset(s) for s in state.sris}
        state.nsris = [r for r in state.ris if frozenset(r) not in sri_fsets]
        state.icount = calculate_Icount_MRC_MIN(state.ris)

        # Cập nhật nsri_index/supports theo NSRI mới trên sanitized_db hiện tại
        item_tids = _build_item_tids(state.sanitized_db)
        nsri_index, nsri_supports = _build_index_from_tids(state.nsris, item_tids)
        item_to_nsris = defaultdict(list)
        for nk in nsri_supports:
            for it in nk:
                item_to_nsris[it].append(nk)
        c["nsri_index"] = nsri_index
        c["nsri_supports"] = nsri_supports
        c["item_to_nsris"] = item_to_nsris

        fi = mine_frequent_itemsets_eclat(state.get_active_sanitized_db(), state.fi_min_freq)
        c["F"] = compute_f_counts(fi)
        c["E"] = count_1item_support(state.sanitized_db)

        for idx, tx in enumerate(state.sanitized_db):
            if state.orig_db[idx]:
                state.rare_counts[idx] = compute_Rcount_single(tx, state.rare_sets)
            else:
                state.rare_counts[idx] = 0.0
    else:
        for new_idx in new_indices:
            state.rare_counts[new_idx] = compute_Rcount_single(
                state.sanitized_db[new_idx], state.rare_sets
            )

    _recompute_sn_from_supports(c, state.delta)

    # 4. Chạy DM-MRC cục bộ chỉ trên các SRI bị ảnh hưởng
    affected_sris = [sri for sri in state.sris if c["sri_supports"][tuple(sri)] >= state.delta]
    edits = _run_dm_local_on_sris(state, affected_sris)

    stats = {
        "inserted": len(new_indices),
        "deleted": len(deleted_indices),
        "change_ratio": change_ratio,
        "remined": remined,
        "affected_sris": len(affected_sris),
        "edits": edits,
    }
    return state, state.get_active_sanitized_db(), stats


def dm_incremental_mrc(
    d_old,
    d_new,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    state=None,
    mode="score",
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    lam=1.0,
    fi_min_freq=None,
    f_strategy="static",
    f_batch_k=10,
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
    min_freq=None,
    max_freq=None,
):
    """Giao diện chuẩn tích hợp DM-MRC (A) + Incremental MRC (S)."""
    if state is None:
        state, _ = init_dm_incremental_state(
            d_old,
            rare_itemsets,
            sensitive_rare_itemsets,
            delta,
            mode=mode,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            lam=lam,
            fi_min_freq=fi_min_freq,
            f_strategy=f_strategy,
            f_batch_k=f_batch_k,
            min_freq=min_freq,
            max_freq=max_freq,
        )

    deleted_indices, inserted_txs = _diff_databases(state.get_active_orig_db(), d_new)
    if deleted_indices:
        active_indices = [idx for idx, t in enumerate(state.orig_db) if len(t) > 0]
        deleted_indices = [active_indices[i] for i in deleted_indices]

    return apply_delta_dm_mrc(
        state,
        inserted_txs=inserted_txs,
        deleted_indices=deleted_indices,
        delta_new=delta_new,
        ri_strategy=ri_strategy,
        remining_threshold=remining_threshold,
    )
