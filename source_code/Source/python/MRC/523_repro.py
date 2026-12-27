"""
523_repro.py — Baseline tái hiện chuẩn MRC-MIN và MRC-MAX (baibao.pdf, Chen et al., 2025).

Vị trí trong ma trận đối chiếu 2x2 của thư mục MRC/:
  ┌──────────────────────────┬──────────────────────┬──────────────────────────┐
  │ File                     │ Phá hòa tất định?    │ Tối ưu cấu trúc dữ liệu? │
  ├──────────────────────────┼──────────────────────┼──────────────────────────┤
  │ 523_repro.py (file này)  │ KHÔNG                │ KHÔNG                    │
  │ 523_tiebreak_only.py     │ CÓ                   │ KHÔNG                    │
  │ 523_optstruct_only.py    │ KHÔNG                │ CÓ                       │
  │ 52300043_52300134.py     │ CÓ                   │ CÓ                       │
  └──────────────────────────┴──────────────────────┴──────────────────────────┘

Đã sửa đủ 6 sai lệch của code GitHub tác giả (MY_MIN.py, MY_MAX.py):
  1. MRC-MIN tính Icount trên TẤT CẢ RIs (không phải chỉ SRIs).
  2. MRC-MAX tính Icount trên NSRIs = RIs \\ SRIs (không đếm trùng RIs + SRIs).
  3. Rcount dùng INDEX giao dịch làm key (không dùng tuple nội dung → tránh reset 0.0).
  4. Điều kiện dừng `while supports[sri_key] >= delta:` (không tách rời khỏi sensi).
  5. Cập nhật index_table bằng INDEX giao dịch (không so `t_vic == database[...]`).
  6. Bỏ điều kiện sai `key != srk` và biến `del_value` đơn trị → cập nhật mọi SRI chứa item_vic.

KHÔNG phá hòa tất định:
  - Giao dịch: `min(candidates, key=lambda idx: rare_counts[idx])` (không kèm `idx`).
  - Item: `min/max(sri, key=lambda it: icount.get(it, 0))` (không kèm `it`).
  (Giống bài báo gốc & hàm min/max mặc định của Python.)

KHÔNG tối ưu cấu trúc dữ liệu:
  - Không dùng `frozenset` cho RIs, không tiền xử lý `[set(t) ...]` cho database.
  - `index_table` lưu dạng `list`, xóa phần tử bằng vòng `while` + `pop(m)`.
  - Không gọi `_assert_index_consistency`.
"""

from collections import defaultdict
import importlib.util
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_utils():
    """Chỉ nạp các hàm kiểm soát đầu vào & I/O/đánh giá dùng chung từ 52300043_52300134.py."""
    spec = importlib.util.spec_from_file_location(
        "mrc_523_utils_for_repro", os.path.join(BASE_DIR, "52300043_52300134.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_UTILS = _load_utils()
validate_inputs = _UTILS.validate_inputs
read_itemsets = _UTILS.read_itemsets
save_database = _UTILS.save_database


def compute_Rcount_single(transaction, rare_itemsets):
    """Definition 5: (1 + RC(T)) / |T|, bản chưa tối ưu (so tập con lặp lại trên list)."""
    if not transaction:
        return 0.0
    rc = 0
    for rare_itemset in rare_itemsets:
        if set(rare_itemset).issubset(set(transaction)):
            rc += 1
    return (1 + rc) / len(transaction)


def precompute_rare_counts(database, rare_itemsets):
    """Tính Rcount với key là INDEX giao dịch (sửa lỗi #3 của GitHub)."""
    rare_counts = defaultdict(float)
    for idx, transaction in enumerate(database):
        rare_counts[idx] = compute_Rcount_single(transaction, rare_itemsets)
    return rare_counts


def calculate_Icount_MRC_MIN(rare_itemsets):
    """MRC-MIN: đếm số lần mỗi item xuất hiện trong TẤT CẢ RIs (sửa lỗi #1)."""
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        for item in dict.fromkeys(itemset):
            icount[item] += 1
    return icount


def calculate_Icount_MRC_MAX(rare_itemsets, sensitive_rare_itemsets):
    """MRC-MAX: đếm trên NSRIs = RIs \\ SRIs, không dùng frozenset (sửa lỗi #2)."""
    sri_sigs = {tuple(sorted(s)) for s in sensitive_rare_itemsets}
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        if tuple(sorted(itemset)) not in sri_sigs:
            for item in dict.fromkeys(itemset):
                icount[item] += 1
    return icount


def compute_supports(sensitive_rare_itemsets, database):
    """Tính support trực tiếp trên list giao dịch (chưa tối ưu)."""
    supports = {}
    for sri in sensitive_rare_itemsets:
        sup = 0
        for trans in database:
            if set(sri).issubset(set(trans)):
                sup += 1
        supports[tuple(sri)] = sup
    return supports


def build_index_table(database, sensitive_rare_itemsets):
    """Xây bảng chỉ mục SRI -> list INDEX giao dịch (sửa lỗi #5, không dùng set)."""
    index_table = {}
    for sri in sensitive_rare_itemsets:
        index_table[tuple(sri)] = [
            idx for idx, trans in enumerate(database) if set(sri).issubset(set(trans))
        ]
    return index_table


def select_victim_transaction(candidate_indices, rare_counts):
    """KHÔNG phá hòa tất định: chỉ so sánh giá trị rare_counts[idx]."""
    return min(candidate_indices, key=lambda idx: rare_counts[idx])


def _run_mrc_repro(database, rare_itemsets, sensitive_rare_itemsets, delta, mode, strict_validation=True):
    sanitized_db, unique_ris, unique_sris, _ = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )

    if mode == "min":
        icount = calculate_Icount_MRC_MIN(unique_ris)
    elif mode == "max":
        icount = calculate_Icount_MRC_MAX(unique_ris, unique_sris)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    rare_counts = precompute_rare_counts(sanitized_db, unique_ris)
    index_table = build_index_table(sanitized_db, unique_sris)
    supports = compute_supports(unique_sris, sanitized_db)

    for sri in unique_sris:
        sri_key = tuple(sri)
        while supports[sri_key] >= delta:
            candidates = index_table[sri_key]
            if not candidates:
                break

            # KHÔNG phá hòa tất định ở cả bước chọn giao dịch lẫn chọn item
            victim_idx = select_victim_transaction(candidates, rare_counts)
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
            rare_counts[victim_idx] = compute_Rcount_single(victim_trans, unique_ris)

            # Cập nhật mọi SRI chứa victim_item (sửa lỗi #6), duyệt list + pop(m) (chưa tối ưu)
            for other_key, idx_list in index_table.items():
                if victim_item in other_key:
                    m = 0
                    while m < len(idx_list):
                        if idx_list[m] == victim_idx:
                            idx_list.pop(m)
                            supports[other_key] -= 1
                            break
                        m += 1

    return sanitized_db


def mrc_min(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    return _run_mrc_repro(
        database, rare_itemsets, sensitive_rare_itemsets, delta, mode="min", strict_validation=strict_validation
    )


def mrc_max(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    return _run_mrc_repro(
        database, rare_itemsets, sensitive_rare_itemsets, delta, mode="max", strict_validation=strict_validation
    )


if __name__ == "__main__":
    D = [
        ["a", "b", "d", "f", "g"], ["a", "c", "e"], ["a", "f", "g"],
        ["b", "c", "e", "f", "g"], ["c", "d", "f", "g"], ["a", "c", "d", "e", "g"],
        ["a", "c", "d", "f"], ["d", "e", "g"], ["b", "d", "f"], ["a", "d", "g"],
    ]
    ri_sups = _UTILS.mine_rare_itemsets_apriori(D, 0.3, 0.5)
    RIs = [sorted(r) for r in ri_sups.keys()]
    SRIs = [["a", "d", "g"], ["e", "g"], ["b", "f"]]
    for label, fn in [("MRC-MIN", mrc_min), ("MRC-MAX", mrc_max)]:
        san = fn(D, RIs, SRIs, 3.0)
        met = _UTILS.evaluate_sanitization(D, san, ri_sups, _UTILS.mine_rare_itemsets_apriori(san, 0.3, 0.5), SRIs)
        print(f"523_repro {label}: HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} ISS={met['ISS']:.4f} DSS={met['DSS']:.4f}")
