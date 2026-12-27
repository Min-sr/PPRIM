"""
PHẦN 3 (v2): DM-Incremental-MRC v2 (Tích hợp DM-MRC v2 dùng F_border + Incremental MRC v2)
"""

from collections import defaultdict

from dm_mrc_v2 import (
    _build_index_from_tids_v2,
    _build_item_tids_v2,
    dynamic_update_state_v2,
    init_criteria_v2,
    select_pareto_v2,
    select_score_v2,
)
from incremental_mrc_v2 import _diff_databases_v2
from mrc_core_v2 import (
    calculate_Icount_MRC_MIN,
    compute_F_border,
    compute_Rcount_single,
    count_1item_support,
    mine_rare_itemsets_apriori,
    precompute_rare_counts,
    select_victim_transaction,
    validate_inputs,
)


class DMIncrementalStateV2:
    """Lưu trạng thái tích hợp DM-MRC v2 + Incremental MRC v2."""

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
        self.criteria = criteria_state
        self.delta = delta
        self.mode = mode
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.active_count = sum(1 for t in orig_db if len(t) > 0)
        self.total_edits = 0

    def get_active_orig_db(self):
        return [t for t in self.orig_db if len(t) > 0]

    def get_active_sanitized_db(self):
        return [t for idx, t in enumerate(self.sanitized_db) if len(self.orig_db[idx]) > 0]


def _run_dm_local_on_sris_v2(state, target_sris):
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
                item_vic = select_score_v2(
                    cand_items,
                    state.criteria["S"],
                    state.criteria["N"],
                    state.criteria["F_border"],
                    state.criteria["E"],
                    alpha=state.alpha,
                    beta=state.beta,
                    gamma=state.gamma,
                    lam=state.lam,
                    icount=state.icount,
                )
            else:
                item_vic = select_pareto_v2(
                    cand_items,
                    state.criteria["S"],
                    state.criteria["N"],
                    state.criteria["F_border"],
                    state.criteria["E"],
                    icount=state.icount,
                )

            victim_trans.remove(item_vic)
            edits += 1
            state.total_edits += 1
            state.rare_counts[victim_idx] = compute_Rcount_single(victim_trans, state.rare_sets)

            dynamic_update_state_v2(
                item_vic,
                victim_idx,
                state.delta,
                state.criteria,
                state.icount,
                dynamic_criteria=True,
                dynamic_icount=True,
            )

    return edits


def init_dm_incremental_state_v2(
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
    min_freq=None,
    max_freq=None,
    strict_validation=True,
):
    if mode not in ("score", "pareto"):
        raise ValueError(f"mode không hợp lệ: {mode}")

    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )
    orig_db = [t.copy() for t in sanitized_db]

    icount = calculate_Icount_MRC_MIN(unique_ris)
    rare_counts = precompute_rare_counts(sanitized_db, unique_ris)
    criteria_state = init_criteria_v2(
        sanitized_db,
        unique_ris,
        unique_sris,
        unique_nsris,
        delta,
        f_border_mode=f_border_mode,
        border_margin_ratio=border_margin_ratio,
    )

    state = DMIncrementalStateV2(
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
        min_freq=min_freq,
        max_freq=max_freq,
    )
    affected = [sri for sri in state.sris if state.criteria["sri_supports"][tuple(sri)] >= state.delta]
    _run_dm_local_on_sris_v2(state, affected)
    return state, state.get_active_sanitized_db()


def _recompute_snf_from_supports_v2(criteria, unique_nsris, unique_sris, delta):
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

    fb_mode = criteria["f_border_mode"]
    if fb_mode == "rare_active":
        F_border = compute_F_border(unique_nsris, criteria["nsri_supports"], delta)
    elif fb_mode == "rare_active_all":
        F_border = compute_F_border(
            unique_nsris,
            criteria["nsri_supports"],
            delta,
            unique_sris=unique_sris,
            sri_supports=criteria["sri_supports"],
            include_active_sri=True,
        )
    else:
        upper_near = delta * (1.0 + criteria["border_margin_ratio"])
        F_border = defaultdict(int)
        for nk, sup in criteria["nsri_supports"].items():
            if delta <= sup < upper_near:
                for it in nk:
                    F_border[it] += 1

    criteria["S"] = S
    criteria["N"] = N
    criteria["F_border"] = F_border


def apply_delta_dm_mrc_v2(
    state,
    inserted_txs=(),
    deleted_indices=(),
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
):
    old_delta = state.delta
    if delta_new is not None:
        state.delta = delta_new

    if not inserted_txs and not deleted_indices and state.delta == old_delta:
        return state, state.get_active_sanitized_db(), {"affected_sris": 0, "edits": 0, "remined": False}

    old_active = max(1, state.active_count)
    c = state.criteria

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

        item_tids = _build_item_tids_v2(state.sanitized_db)
        nsri_index, nsri_supports = _build_index_from_tids_v2(state.nsris, item_tids)
        item_to_nsris = defaultdict(list)
        for nk in nsri_supports:
            for it in nk:
                item_to_nsris[it].append(nk)
        c["nsri_index"] = nsri_index
        c["nsri_supports"] = nsri_supports
        c["item_to_nsris"] = item_to_nsris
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

    _recompute_snf_from_supports_v2(c, state.nsris, state.sris, state.delta)

    affected_sris = [sri for sri in state.sris if c["sri_supports"][tuple(sri)] >= state.delta]
    edits = _run_dm_local_on_sris_v2(state, affected_sris)

    stats = {
        "inserted": len(new_indices),
        "deleted": len(deleted_indices),
        "change_ratio": change_ratio,
        "remined": remined,
        "affected_sris": len(affected_sris),
        "edits": edits,
    }
    return state, state.get_active_sanitized_db(), stats


def dm_incremental_mrc_v2(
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
    f_border_mode="rare_active",
    border_margin_ratio=0.05,
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
    min_freq=None,
    max_freq=None,
):
    if state is None:
        state, _ = init_dm_incremental_state_v2(
            d_old,
            rare_itemsets,
            sensitive_rare_itemsets,
            delta,
            mode=mode,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            lam=lam,
            f_border_mode=f_border_mode,
            border_margin_ratio=border_margin_ratio,
            min_freq=min_freq,
            max_freq=max_freq,
        )

    deleted_indices, inserted_txs = _diff_databases_v2(state.get_active_orig_db(), d_new)
    if deleted_indices:
        active_indices = [idx for idx, t in enumerate(state.orig_db) if len(t) > 0]
        deleted_indices = [active_indices[i] for i in deleted_indices]

    return apply_delta_dm_mrc_v2(
        state,
        inserted_txs=inserted_txs,
        deleted_indices=deleted_indices,
        delta_new=delta_new,
        ri_strategy=ri_strategy,
        remining_threshold=remining_threshold,
    )
