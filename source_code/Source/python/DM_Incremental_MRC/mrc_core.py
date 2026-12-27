"""
Lớp lõi dùng chung cho DM-MRC, Incremental MRC và DM-Incremental-MRC.
Tái sử dụng (import động, không chỉnh sửa) các hàm chuẩn đã kiểm chứng từ
MRC/52300043_52300134.py.
"""

from collections import defaultdict
import importlib.util
import math
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MRC_DIR = os.path.join(BASE_DIR, "Source", "python", "MRC")
FROZEN_DIR = os.path.join(BASE_DIR, "data", "reconstructed_datasets")


def load_523_module():
    """Nạp động MRC/52300043_52300134.py mà không làm thay đổi mã nguồn cũ."""
    path = os.path.join(MRC_DIR, "52300043_52300134.py")
    spec = importlib.util.spec_from_file_location("mrc_523_opt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MRC_MOD = load_523_module()

read_itemsets = _MRC_MOD.read_itemsets
save_database = _MRC_MOD.save_database
validate_inputs = _MRC_MOD.validate_inputs
precompute_rare_counts = _MRC_MOD.precompute_rare_counts
compute_Rcount_single = _MRC_MOD.compute_Rcount_single
calculate_Icount_MRC_MIN = _MRC_MOD.calculate_Icount_MRC_MIN
calculate_Icount_MRC_MAX = _MRC_MOD.calculate_Icount_MRC_MAX
compute_supports = _MRC_MOD.compute_supports
build_index_table = _MRC_MOD.build_index_table
select_victim_transaction = _MRC_MOD.select_victim_transaction
mine_rare_itemsets_apriori = _MRC_MOD.mine_rare_itemsets_apriori
evaluate_sanitization = _MRC_MOD.evaluate_sanitization
mrc_min_baseline = _MRC_MOD.mrc_min
mrc_max_baseline = _MRC_MOD.mrc_max


def mine_frequent_itemsets_eclat(database, min_freq):
    """
    Khai phá tất cả frequent itemsets {X : sup(X)/|D| >= min_freq} bằng Eclat TID-set.
    Dùng để tính tiêu chí F(i) trong DM-MRC.
    """
    n_tx = len(database)
    if n_tx == 0:
        return {}
    if not (0 < min_freq <= 1):
        raise ValueError(f"Ngưỡng min_freq không hợp lệ cho FI: {min_freq}")

    min_sup = math.ceil(min_freq * n_tx - 1e-12)
    item_tids = defaultdict(set)
    for tid, trans in enumerate(database):
        for it in set(trans):
            item_tids[it].add(tid)

    freq_items = sorted(
        [(it, tids) for it, tids in item_tids.items() if len(tids) >= min_sup],
        key=lambda x: (len(x[1]), x[0]),
    )
    frequent = {}

    def _eclat(prefix, candidates):
        for idx, (it, tids) in enumerate(candidates):
            new_prefix = prefix | {it}
            frequent[new_prefix] = len(tids)
            next_cands = []
            for j in range(idx + 1, len(candidates)):
                it2, tids2 = candidates[j]
                inter = tids & tids2
                if len(inter) >= min_sup:
                    next_cands.append((it2, inter))
            if next_cands:
                _eclat(new_prefix, next_cands)

    _eclat(frozenset(), freq_items)
    return frequent


def count_1item_support(database):
    """Đếm support từng 1-item trong database (dùng làm E(i))."""
    sup = defaultdict(int)
    for trans in database:
        for it in set(trans):
            sup[it] += 1
    return sup


def compute_full_metrics(orig_db, san_db, orig_ri_sups, sri_list, min_freq, max_freq, delta=None):
    """
    Tính đầy đủ các chỉ số đánh giá: HF, MC, AC, ISS, DSS, Edit Count,
    Modified Tx (%), Lost NSRI, Artificial RI, Unhidden SRI.
    """
    san_ri_sups = mine_rare_itemsets_apriori(san_db, min_freq, max_freq)
    met = evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sri_list)

    sri_set = {frozenset(s) for s in sri_list}
    orig_ri = set(orig_ri_sups.keys())
    san_ri = set(san_ri_sups.keys())
    nsri = orig_ri - sri_set
    nsri_prime = san_ri - sri_set

    edit_count = sum(len(t_o) - len(t_s) for t_o, t_s in zip(orig_db, san_db))
    modified_tx = sum(
        1 for t_o, t_s in zip(orig_db, san_db) if len(t_o) != len(t_s) or set(t_o) != set(t_s)
    )
    met["edit_count"] = edit_count
    met["modified_tx"] = modified_tx
    met["modified_tx_pct"] = (modified_tx / len(orig_db) * 100.0) if orig_db else 0.0
    met["lost_nsri"] = len(nsri - nsri_prime)
    met["artificial_ri"] = len(nsri_prime - nsri)
    met["unhidden_sri"] = len(sri_set & san_ri)

    if delta is not None:
        post_sups = compute_supports(sri_list, san_db)
        met["max_sri_sup_after"] = max(post_sups.values(), default=0)
        met["all_below_delta"] = all(v < delta for v in post_sups.values())
    return met
