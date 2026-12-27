"""
523_optstruct_only.py — MRC-MIN và MRC-MAX: sửa 6 sai lệch + tối ưu cấu trúc dữ liệu, KHÔNG phá hòa.

Vị trí trong ma trận đối chiếu 2x2 của thư mục MRC/:
  ┌──────────────────────────────┬──────────────────────┬──────────────────────────┐
  │ File                         │ Phá hòa tất định?    │ Tối ưu cấu trúc dữ liệu? │
  ├──────────────────────────────┼──────────────────────┼──────────────────────────┤
  │ 523_repro.py                 │ KHÔNG                │ KHÔNG                    │
  │ 523_tiebreak_only.py         │ CÓ                   │ KHÔNG                    │
  │ 523_optstruct_only.py (này)  │ KHÔNG                │ CÓ                       │
  │ 52300043_52300134.py         │ CÓ                   │ CÓ                       │
  └──────────────────────────────┴──────────────────────┴──────────────────────────┘

Đã sửa đủ 6 sai lệch của code GitHub tác giả (MY_MIN.py, MY_MAX.py):
  1. MRC-MIN tính Icount trên TẤT CẢ RIs.
  2. MRC-MAX tính Icount trên NSRIs = RIs \\ SRIs.
  3. Rcount dùng INDEX giao dịch làm key.
  4. Điều kiện dừng `while supports[sri_key] >= delta:`.
  5. Cập nhật index_table bằng INDEX giao dịch.
  6. Bỏ lỗi `key != srk` và `del_value` đơn trị.

CÓ tối ưu cấu trúc dữ liệu (giống 52300043_52300134.py):
  - Tiền chuyển `rare_sets = [frozenset(r) ...]` và `set(trans)` 1 lần.
  - `index_table` lưu dạng `dict[tuple, set]` (xóa O(1)).
  - Kiểm tra bất biến `_assert_index_consistency` trước và sau vòng lặp.

KHÔNG phá hòa tất định:
  - Giao dịch: `min(candidates, key=lambda idx: rare_counts[idx])` trên `set` (phụ thuộc thứ tự set!).
  - Item: `min/max(sri, key=lambda it: icount.get(it, 0))` (không kèm `it`).
"""

import importlib.util
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_opt_mod():
    spec = importlib.util.spec_from_file_location(
        "mrc_523_opt_for_optstruct", os.path.join(BASE_DIR, "52300043_52300134.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_OPT = _load_opt_mod()
validate_inputs = _OPT.validate_inputs
read_itemsets = _OPT.read_itemsets
save_database = _OPT.save_database
_to_frozensets = _OPT._to_frozensets
precompute_rare_counts = _OPT.precompute_rare_counts
compute_Rcount_single = _OPT.compute_Rcount_single
calculate_Icount_MRC_MIN = _OPT.calculate_Icount_MRC_MIN
calculate_Icount_MRC_MAX = _OPT.calculate_Icount_MRC_MAX
compute_supports = _OPT.compute_supports
build_index_table = _OPT.build_index_table
_assert_index_consistency = _OPT._assert_index_consistency


def select_victim_transaction_no_tiebreak(candidate_indices, rare_counts):
    """KHÔNG phá hòa tất định: chỉ so sánh rare_counts[idx] (phụ thuộc thứ tự duyệt set)."""
    return min(candidate_indices, key=lambda idx: rare_counts[idx])


def _run_mrc_optstruct_only(database, rare_itemsets, sensitive_rare_itemsets, delta, mode, strict_validation=True):
    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )
    rare_sets = _to_frozensets(unique_ris)

    # Bước 1: tiền xử lý tối ưu (frozenset)
    if mode == "min":
        icount = calculate_Icount_MRC_MIN(unique_ris)
    elif mode == "max":
        icount = calculate_Icount_MRC_MAX(unique_ris, unique_sris)
        assert len(unique_nsris) == len(unique_ris) - len(unique_sris)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    rare_counts = precompute_rare_counts(sanitized_db, rare_sets)

    # Bước 2: index_table dùng set O(1) + kiểm tra bất biến
    index_table = {k: set(v) for k, v in build_index_table(sanitized_db, unique_sris).items()}
    supports = compute_supports(unique_sris, sanitized_db)
    _assert_index_consistency(index_table, supports)

    # Bước 3: ẩn từng SRI — KHÔNG phá hòa tất định
    for sri in unique_sris:
        sri_key = tuple(sri)
        while supports[sri_key] >= delta:
            candidates = index_table.get(sri_key)
            if not candidates:
                break

            victim_idx = select_victim_transaction_no_tiebreak(candidates, rare_counts)
            victim_trans = sanitized_db[victim_idx]

            if mode == "min":
                victim_item = min(sri, key=lambda it: icount.get(it, 0))
            else:
                victim_item = max(sri, key=lambda it: icount.get(it, 0))

            if victim_item not in victim_trans:
                candidates.remove(victim_idx)
                supports[sri_key] = len(candidates)
                continue

            victim_trans.remove(victim_item)
            rare_counts[victim_idx] = compute_Rcount_single(victim_trans, rare_sets)

            for other_key, idx_set in index_table.items():
                if victim_item in other_key and victim_idx in idx_set:
                    idx_set.remove(victim_idx)
                    supports[other_key] -= 1

    _assert_index_consistency(index_table, supports, sanitized_db)
    return sanitized_db


def mrc_min(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    return _run_mrc_optstruct_only(
        database, rare_itemsets, sensitive_rare_itemsets, delta, mode="min", strict_validation=strict_validation
    )


def mrc_max(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    return _run_mrc_optstruct_only(
        database, rare_itemsets, sensitive_rare_itemsets, delta, mode="max", strict_validation=strict_validation
    )


if __name__ == "__main__":
    D = [
        ["a", "b", "d", "f", "g"], ["a", "c", "e"], ["a", "f", "g"],
        ["b", "c", "e", "f", "g"], ["c", "d", "f", "g"], ["a", "c", "d", "e", "g"],
        ["a", "c", "d", "f"], ["d", "e", "g"], ["b", "d", "f"], ["a", "d", "g"],
    ]
    ri_sups = _OPT.mine_rare_itemsets_apriori(D, 0.3, 0.5)
    RIs = [sorted(r) for r in ri_sups.keys()]
    SRIs = [["a", "d", "g"], ["e", "g"], ["b", "f"]]
    for label, fn in [("MRC-MIN", mrc_min), ("MRC-MAX", mrc_max)]:
        san = fn(D, RIs, SRIs, 3.0)
        met = _OPT.evaluate_sanitization(D, san, ri_sups, _OPT.mine_rare_itemsets_apriori(san, 0.3, 0.5), SRIs)
        print(f"523_optstruct_only {label}: HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} ISS={met['ISS']:.4f} DSS={met['DSS']:.4f}")
