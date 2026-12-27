"""
PHẦN 2 (v2): Incremental MRC v2 (S)
Độc lập hoàn toàn trong DM_Incremental_MRC_v2/, bổ sung log chi tiết cho
phân tích sai khác ΔD (remined, affected_sris, victim choices).
"""

from collections import Counter, defaultdict

from mrc_core_v2 import (
    calculate_Icount_MRC_MAX,
    calculate_Icount_MRC_MIN,
    compute_Rcount_single,
    mine_rare_itemsets_apriori,
    precompute_rare_counts,
    select_victim_transaction,
    validate_inputs,
)


class IncrementalMRCStateV2:
    """Lưu trạng thái giữa các lần cập nhật gia tăng của MRC v2."""

    def __init__(
        self,
        orig_db,
        sanitized_db,
        ris,
        sris,
        nsris,
        tid_set,
        supports,
        rare_counts,
        icount,
        delta,
        mode="min",
        min_freq=None,
        max_freq=None,
    ):
        self.orig_db = orig_db
        self.sanitized_db = sanitized_db
        self.ris = ris
        self.rare_sets = [frozenset(r) for r in ris]
        self.sris = sris
        self.nsris = nsris
        self.tid_set = tid_set
        self.supports = supports
        self.rare_counts = rare_counts
        self.icount = icount
        self.delta = delta
        self.mode = mode
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.item_to_sris = defaultdict(list)
        for sri in sris:
            sk = tuple(sri)
            for it in sk:
                self.item_to_sris[it].append(sk)
        self.active_count = sum(1 for t in orig_db if len(t) > 0)

    def get_active_orig_db(self):
        return [t for t in self.orig_db if len(t) > 0]

    def get_active_sanitized_db(self):
        return [t for idx, t in enumerate(self.sanitized_db) if len(self.orig_db[idx]) > 0]


def _build_sri_tid_sets_v2(database, unique_sris):
    item_tids = defaultdict(set)
    for idx, trans in enumerate(database):
        for it in trans:
            item_tids[it].add(idx)

    tid_set = {}
    supports = {}
    for sri in unique_sris:
        sk = tuple(sri)
        sets = [item_tids.get(it, set()) for it in sri]
        sets.sort(key=len)
        matched = sets[0].copy() if sets else set()
        for s in sets[1:]:
            matched &= s
            if not matched:
                break
        tid_set[sk] = matched
        supports[sk] = len(matched)
    return tid_set, supports


def _run_mrc_on_sris_v2(state, target_sris, trace_log=None):
    edits = 0
    for sri in target_sris:
        sk = tuple(sri)
        while state.supports[sk] >= state.delta:
            candidates = state.tid_set.get(sk)
            if not candidates:
                break

            victim_idx = select_victim_transaction(candidates, state.rare_counts)
            victim_trans = state.sanitized_db[victim_idx]

            if state.mode == "min":
                item_vic = min(sri, key=lambda it: (state.icount.get(it, 0), it))
            else:
                item_vic = max(sri, key=lambda it: (state.icount.get(it, 0), it))

            if item_vic not in victim_trans:
                candidates.remove(victim_idx)
                state.supports[sk] = len(candidates)
                continue

            if trace_log is not None:
                trace_log.append({
                    "sri": list(sk),
                    "victim_idx": victim_idx,
                    "rcount": round(state.rare_counts[victim_idx], 6),
                    "item_vic": item_vic,
                })

            victim_trans.remove(item_vic)
            edits += 1
            state.rare_counts[victim_idx] = compute_Rcount_single(victim_trans, state.rare_sets)

            for other_key in state.item_to_sris.get(item_vic, ()):
                idx_set = state.tid_set[other_key]
                if victim_idx in idx_set:
                    idx_set.remove(victim_idx)
                    state.supports[other_key] -= 1
    return edits


def init_incremental_state_v2(
    database,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    mode="min",
    min_freq=None,
    max_freq=None,
    strict_validation=True,
):
    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )
    orig_db = [t.copy() for t in sanitized_db]

    if mode == "min":
        icount = calculate_Icount_MRC_MIN(unique_ris)
    elif mode == "max":
        icount = calculate_Icount_MRC_MAX(unique_ris, unique_sris)
    else:
        raise ValueError(f"mode không hợp lệ: {mode}")

    rare_counts = precompute_rare_counts(sanitized_db, unique_ris)
    tid_set, supports = _build_sri_tid_sets_v2(sanitized_db, unique_sris)

    state = IncrementalMRCStateV2(
        orig_db=orig_db,
        sanitized_db=sanitized_db,
        ris=unique_ris,
        sris=unique_sris,
        nsris=unique_nsris,
        tid_set=tid_set,
        supports=supports,
        rare_counts=rare_counts,
        icount=icount,
        delta=delta,
        mode=mode,
        min_freq=min_freq,
        max_freq=max_freq,
    )
    affected = [sri for sri in state.sris if state.supports[tuple(sri)] >= state.delta]
    _run_mrc_on_sris_v2(state, affected)
    return state, state.get_active_sanitized_db()


def apply_delta_mrc_v2(
    state,
    inserted_txs=(),
    deleted_indices=(),
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
    capture_trace=False,
):
    if ri_strategy not in ("static", "remine", "hybrid"):
        raise ValueError(f"ri_strategy không hợp lệ: {ri_strategy}")

    if delta_new is not None:
        state.delta = delta_new

    old_active = max(1, state.active_count)

    for idx in deleted_indices:
        if idx < 0 or idx >= len(state.sanitized_db):
            continue
        tx_san = state.sanitized_db[idx]
        if tx_san:
            tx_set = set(tx_san)
            for it in tx_set:
                for sk in state.item_to_sris.get(it, ()):
                    if idx in state.tid_set[sk]:
                        state.tid_set[sk].remove(idx)
                        state.supports[sk] -= 1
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
        for it in tx_set:
            for sk in state.item_to_sris.get(it, ()):
                if sk in seen_sk:
                    continue
                seen_sk.add(sk)
                if set(sk).issubset(tx_set):
                    state.tid_set[sk].add(new_idx)
                    state.supports[sk] += 1

    change_ratio = (len(deleted_indices) + len(new_indices)) / old_active
    remined = False
    old_ri_count = len(state.ris)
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
        state.icount = (
            calculate_Icount_MRC_MIN(state.ris)
            if state.mode == "min"
            else calculate_Icount_MRC_MAX(state.ris, state.sris)
        )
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

    affected_sris = [sri for sri in state.sris if state.supports[tuple(sri)] >= state.delta]
    trace_log = [] if capture_trace else None
    edits = _run_mrc_on_sris_v2(state, affected_sris, trace_log=trace_log)

    stats = {
        "inserted": len(new_indices),
        "deleted": len(deleted_indices),
        "change_ratio": change_ratio,
        "remined": remined,
        "old_ri_count": old_ri_count,
        "new_ri_count": len(state.ris),
        "affected_sris": len(affected_sris),
        "affected_sri_list": affected_sris,
        "edits": edits,
    }
    if capture_trace:
        stats["trace_log"] = trace_log
    return state, state.get_active_sanitized_db(), stats


def _diff_databases_v2(d_old, d_new):
    clean_old = [list(dict.fromkeys(t)) for t in d_old if t]
    clean_new = [list(dict.fromkeys(t)) for t in d_new if t]

    if len(clean_new) >= len(clean_old) and clean_new[: len(clean_old)] == clean_old:
        return [], clean_new[len(clean_old) :]

    new_counts = Counter(tuple(t) for t in clean_new)
    deleted_indices = []
    for idx, tx in enumerate(clean_old):
        key = tuple(tx)
        if new_counts[key] > 0:
            new_counts[key] -= 1
        else:
            deleted_indices.append(idx)

    inserted_txs = []
    for key, cnt in new_counts.items():
        for _ in range(cnt):
            inserted_txs.append(list(key))
    return deleted_indices, inserted_txs


def incremental_mrc_v2(
    d_old,
    d_new,
    rare_itemsets,
    sensitive_rare_itemsets,
    delta,
    state=None,
    mode="min",
    delta_new=None,
    ri_strategy="hybrid",
    remining_threshold=0.05,
    min_freq=None,
    max_freq=None,
    capture_trace=False,
):
    if state is None:
        state, _ = init_incremental_state_v2(
            d_old,
            rare_itemsets,
            sensitive_rare_itemsets,
            delta,
            mode=mode,
            min_freq=min_freq,
            max_freq=max_freq,
        )

    deleted_indices, inserted_txs = _diff_databases_v2(state.get_active_orig_db(), d_new)
    if deleted_indices:
        active_indices = [idx for idx, t in enumerate(state.orig_db) if len(t) > 0]
        deleted_indices = [active_indices[i] for i in deleted_indices]

    return apply_delta_mrc_v2(
        state,
        inserted_txs=inserted_txs,
        deleted_indices=deleted_indices,
        delta_new=delta_new,
        ri_strategy=ri_strategy,
        remining_threshold=remining_threshold,
        capture_trace=capture_trace,
    )
