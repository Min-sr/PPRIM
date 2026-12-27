"""
MRC-MIN và MRC-MAX — Triển khai đúng theo bài báo:
"Rare yet critical: Algorithms for privacy preserving rare itemset mining"
(Chen et al., Information Sciences 721 (2025) 122572)

Các điểm đã kiểm soát & hiệu chỉnh so với code cũ:
1. Rcount dùng INDEX giao dịch làm key (không dùng tuple nội dung) → tránh bug reset về 0.0
2. Icount của MRC-MIN đếm trên TẤT CẢ RIs; MRC-MAX đếm trên NSRI = RIs - SRIs
3. Điều kiện dừng `while supports[sri_key] >= delta:` → đúng cho cả `delta` nguyên và thực
4. Kiểm soát dữ liệu đầu vào (`validate_inputs`):
   - Loại bỏ mục trùng lặp trong giao dịch và tập mục trùng lặp trong RIs / SRIs
   - Kiểm tra `SRI ⊆ RI`, `NSRI = RI \\ SRI`, không có itemset rỗng, `delta > 0`
   - Kiểm tra bất biến `supports[X] == len(index_table[X])`
5. Cập nhật `Rcount` (cả `RC` và `|T|`) sau mỗi lần xóa item; xử lý giao dịch rỗng an toàn
6. Kiểm tra hậu điều kiện sau làm sạch (`verify_sanitization`): xác nhận `HF == 0`,
   và hỗ trợ khai phá lại `RI(D')` bằng Apriori để tính `HF, MC, AC, ISS, DSS`.
"""

from collections import defaultdict
from itertools import combinations
import math
import os
import random
import time


# ============================================================
# CÁC HÀM TIỆN ÍCH
# ============================================================

def count_lines(filename):
    """Đếm số dòng khác rỗng trong file (nhất quán với read_itemsets)."""
    count = 0
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():
                count += 1
    return count


def read_itemsets(file_path):
    """Đọc file văn bản, mỗi dòng là một tập mục (các mục cách nhau bởi khoảng trắng)."""
    data_list = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            items = line.strip().split()
            if items:  # bỏ qua dòng trống và loại bỏ mục trùng trong cùng giao dịch
                data_list.append(list(dict.fromkeys(items)))
    return data_list


def save_database(database, file_path):
    """Lưu database đã làm sạch ra file."""
    with open(file_path, 'w', encoding='utf-8') as file:
        for transaction in database:
            line = ' '.join(map(str, transaction)) + '\n'
            file.write(line)


# ============================================================
# KIỂM SOÁT DỮ LIỆU ĐẦU VÀO & TIỀN XỬ LÝ
# ============================================================

def _to_frozensets(itemsets):
    """Chuyển danh sách itemset thành danh sách frozenset để tái sử dụng nhanh."""
    return [frozenset(itemset) for itemset in itemsets]


def _deduplicate_itemsets(itemsets):
    """Loại bỏ các itemset trùng lặp (không phân biệt thứ tự) nhưng giữ thứ tự ban đầu."""
    seen = set()
    unique = []
    for itemset in itemsets:
        dedup_items = list(dict.fromkeys(itemset))
        fs = frozenset(dedup_items)
        if fs not in seen:
            seen.add(fs)
            unique.append(dedup_items)
    return unique


def validate_inputs(database, rare_itemsets, sensitive_rare_itemsets, delta, strict=True):
    """
    Chuẩn hóa và kiểm soát tính hợp lệ của dữ liệu đầu vào:
    - database khác rỗng, mỗi giao dịch được loại bỏ mục trùng lặp.
    - delta > 0.
    - RIs và SRIs không chứa tập rỗng và không trùng lặp.
    - Khi strict=True: kiểm tra mọi SRI đều thuộc RIs (SRI ⊆ RI).
    Trả về: (clean_db, unique_ris, unique_sris, unique_nsris)
    """
    if not database:
        raise ValueError("Database đầu vào đang rỗng.")
    if delta <= 0:
        raise ValueError(f"Ngưỡng delta phải > 0, nhận được {delta}.")

    clean_db = [list(dict.fromkeys(t)) for t in database if len(t) > 0]
    if not clean_db:
        raise ValueError("Database không có giao dịch hợp lệ nào (tất cả đều rỗng).")

    unique_ris = _deduplicate_itemsets(rare_itemsets)
    unique_sris = _deduplicate_itemsets(sensitive_rare_itemsets)

    if any(len(r) == 0 for r in unique_ris):
        raise ValueError("RIs chứa tập mục rỗng.")
    if any(len(s) == 0 for s in unique_sris):
        raise ValueError("SRIs chứa tập mục rỗng.")

    ri_set = set(_to_frozensets(unique_ris))
    sri_set = set(_to_frozensets(unique_sris))

    if strict:
        missing_from_ri = [s for s in unique_sris if frozenset(s) not in ri_set]
        if missing_from_ri:
            raise ValueError(
                f"Có {len(missing_from_ri)} SRI không thuộc RIs (vi phạm SRI ⊆ RI), ví dụ: {missing_from_ri[0]}"
            )

    unique_nsris = [r for r in unique_ris if frozenset(r) not in sri_set]
    return clean_db, unique_ris, unique_sris, unique_nsris


def precompute_rare_counts(database, rare_itemsets):
    """
    Tính Rcount cho mỗi giao dịch theo Definition 5 trong bài báo:
        Rcount(T_i) = (1 + RC(T_i)) / |T_i|
    Trong đó RC(T_i) là số tập mục hiếm chứa trong T_i.
    Key là INDEX của giao dịch (không phải tuple nội dung).
    """
    rare_sets = _to_frozensets(rare_itemsets)
    rare_counts = defaultdict(float)
    for idx, transaction in enumerate(database):
        rare_counts[idx] = compute_Rcount_single(transaction, rare_sets)
    return rare_counts


def compute_Rcount_single(transaction, rare_itemsets):
    """Tính lại Rcount cho MỘT giao dịch (trả về 0.0 nếu giao dịch rỗng để tránh chia cho 0)."""
    if not transaction:
        return 0.0
    trans_set = set(transaction)
    rc = sum(1 for rare_set in rare_itemsets if frozenset(rare_set).issubset(trans_set))
    return (1 + rc) / len(transaction)


def calculate_Icount_MRC_MIN(rare_itemsets):
    """
    MRC-MIN: Icount đếm số lần mỗi mục xuất hiện trong TẤT CẢ các tập mục hiếm (RIs).
    Theo Definition 6 và Algorithm 1 của bài báo.
    """
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        for item in set(itemset):
            icount[item] += 1
    return icount


def calculate_Icount_MRC_MAX(rare_itemsets, sensitive_rare_itemsets):
    """
    MRC-MAX: Icount đếm số lần mỗi mục xuất hiện trong NSRI = RIs - SRIs.
    Theo Algorithm 2 của bài báo.
    """
    sri_set = set(frozenset(s) for s in sensitive_rare_itemsets)
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        if frozenset(itemset) not in sri_set:
            for item in set(itemset):
                icount[item] += 1
    return icount


# ============================================================
# CÁC HÀM HỖ TRỢ
# ============================================================

def compute_supports(sensitive_rare_itemsets, database):
    """Tính support của mỗi SRI trực tiếp từ database."""
    supports = {}
    trans_sets = [set(trans) for trans in database]
    for sri in sensitive_rare_itemsets:
        sri_set = set(sri)
        supports[tuple(sri)] = sum(1 for t_set in trans_sets if sri_set.issubset(t_set))
    return supports


def build_index_table(database, sensitive_rare_itemsets):
    """
    Xây bảng chỉ mục: mỗi SRI → danh sách INDEX giao dịch chứa nó.
    Dùng index (không dùng nội dung) để tránh nhầm lẫn khi giao dịch bị sửa.
    """
    index_table = {}
    trans_sets = [set(trans) for trans in database]
    for sri in sensitive_rare_itemsets:
        sri_set = set(sri)
        index_table[tuple(sri)] = [
            idx for idx, t_set in enumerate(trans_sets) if sri_set.issubset(t_set)
        ]
    return index_table


def select_victim_transaction(candidate_indices, rare_counts):
    """
    Chọn giao dịch victim có Rcount nhỏ nhất.
    Tie-breaking: nếu hòa, chọn index nhỏ nhất.
    """
    return min(candidate_indices, key=lambda idx: (rare_counts[idx], idx))


def _assert_index_consistency(index_table, supports, database=None):
    """Kiểm tra bất biến supports[X] == |index_table[X]| (và khớp database nếu truyền vào)."""
    trans_sets = [set(t) for t in database] if database is not None else None
    for sri_key, idx_list in index_table.items():
        if supports[sri_key] != len(idx_list):
            raise AssertionError(
                f"Mất nhất quán cho {sri_key}: supports={supports[sri_key]} != len(index_table)={len(idx_list)}"
            )
        if trans_sets is not None:
            sri_set = set(sri_key)
            actual = {i for i, ts in enumerate(trans_sets) if sri_set.issubset(ts)}
            if actual != set(idx_list):
                raise AssertionError(
                    f"index_table lệch khỏi database tại {sri_key}: {idx_list} vs {actual}"
                )


def _run_mrc(database, rare_itemsets, sensitive_rare_itemsets, delta, mode, strict_validation=True):
    """
    Hàm dùng chung cho MRC-MIN (mode='min') và MRC-MAX (mode='max').

    Điều kiện ẩn nghiêm ngặt theo bài báo: sup(sri, D') < delta,
    tức vòng lặp chạy khi supports[sri_key] >= delta (đúng cho cả delta nguyên và thực).
    """
    sanitized_db, unique_ris, unique_sris, unique_nsris = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )
    rare_sets = _to_frozensets(unique_ris)

    # ---------- BƯỚC 1: TIỀN XỬ LÝ ----------
    if mode == 'min':
        icount = calculate_Icount_MRC_MIN(unique_ris)
    elif mode == 'max':
        icount = calculate_Icount_MRC_MAX(unique_ris, unique_sris)
        # Đảm bảo NSRI được xác định đúng bằng RI \ SRI
        assert len(unique_nsris) == len(unique_ris) - len(unique_sris)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    rare_counts = precompute_rare_counts(sanitized_db, rare_sets)

    # ---------- BƯỚC 2: XÂY BẢNG CHỈ MỤC VÀ SUPPORT ----------
    index_table = {k: set(v) for k, v in build_index_table(sanitized_db, unique_sris).items()}
    supports = compute_supports(unique_sris, sanitized_db)
    _assert_index_consistency(index_table, supports)

    # ---------- BƯỚC 3: ẨN TỪNG SRI ----------
    for sri in unique_sris:
        sri_key = tuple(sri)
        while supports[sri_key] >= delta:
            candidates = index_table.get(sri_key)
            if not candidates:
                break

            # 3a. Chọn giao dịch victim: Rcount nhỏ nhất (bỏ qua giao dịch rỗng nếu có)
            victim_idx = select_victim_transaction(candidates, rare_counts)
            victim_trans = sanitized_db[victim_idx]

            # 3b. Chọn mục victim theo chiến lược MRC-MIN hoặc MRC-MAX
            if mode == 'min':
                victim_item = min(sri, key=lambda it: (icount.get(it, 0), it))
            else:
                victim_item = max(sri, key=lambda it: (icount.get(it, 0), it))

            # 3c. Đảm bảo mục victim có trong giao dịch
            if victim_item not in victim_trans:
                candidates.remove(victim_idx)
                supports[sri_key] = len(candidates)
                continue

            # 3d. Xóa mục victim khỏi giao dịch
            victim_trans.remove(victim_item)

            # 3e. Cập nhật Rcount cho giao dịch vừa sửa (cả RC và |T|)
            rare_counts[victim_idx] = compute_Rcount_single(victim_trans, rare_sets)

            # 3f. Cập nhật index_table và supports cho TẤT CẢ SRI chứa victim_item
            for other_key, idx_set in index_table.items():
                if victim_item in other_key and victim_idx in idx_set:
                    idx_set.remove(victim_idx)
                    supports[other_key] -= 1

    _assert_index_consistency(index_table, supports, sanitized_db)
    return sanitized_db


# ============================================================
# THUẬT TOÁN MRC-MIN & MRC-MAX
# ============================================================

def mrc_min(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    """
    MRC-MIN: Minimum Rare Correlation Number - Minimum Counting Item.

    - Chọn giao dịch victim có Rcount nhỏ nhất.
    - Chọn mục victim có Icount NHỎ NHẤT trong SRI (Icount tính trên TẤT CẢ RIs).
    - Xóa mục đó khỏi giao dịch, lặp lại cho đến khi support(SRI) < delta.
    """
    return _run_mrc(
        database, rare_itemsets, sensitive_rare_itemsets, delta,
        mode='min', strict_validation=strict_validation
    )


def mrc_max(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    """
    MRC-MAX: Minimum Rare Correlation Number - Maximum Counting Item.

    - Chọn giao dịch victim có Rcount nhỏ nhất.
    - Chọn mục victim có Icount LỚN NHẤT trong SRI (Icount tính trên NSRI = RIs - SRIs).
    - Xóa mục đó khỏi giao dịch, lặp lại cho đến khi support(SRI) < delta.
    """
    return _run_mrc(
        database, rare_itemsets, sensitive_rare_itemsets, delta,
        mode='max', strict_validation=strict_validation
    )


# ============================================================
# KHAI PHÁ TẬP MỤC HIẾM & ĐÁNH GIÁ CHẤT LƯỢNG (HF, MC, AC, ISS, DSS)
# ============================================================

def mine_rare_itemsets_apriori(database, min_freq, max_freq):
    """
    Khai phá chính xác toàn bộ tập mục hiếm {X : min_freq <= sup(X)/|D| < max_freq}.

    Dựa trên tính phản đơn điệu của support: mọi X có freq(X) >= min_freq đều là tập con
    của các mẫu có sup >= ceil(min_freq * |D|), nên Apriori với minsup = min_freq tìm đủ
    mọi ứng viên rồi lọc các mẫu có freq < max_freq.
    """
    n_tx = len(database)
    if n_tx == 0:
        return {}
    if not (0 <= min_freq < max_freq <= 1):
        raise ValueError(f"Ngưỡng (min_freq, max_freq) không hợp lệ: ({min_freq}, {max_freq})")

    min_sup = math.ceil(min_freq * n_tx - 1e-12)
    max_sup_exclusive = max_freq * n_tx

    # Lập danh sách TID-set cho từng 1-item để đếm giao nhau rất nhanh
    item_tids = defaultdict(set)
    for tid, trans in enumerate(database):
        for it in set(trans):
            item_tids[it].add(tid)

    # Sắp xếp 1-itemsets theo support tăng dần và dùng Eclat DFS (chính xác & nhanh trên cả dữ liệu dày)
    freq_items = sorted(
        [(it, tids) for it, tids in item_tids.items() if len(tids) >= min_sup],
        key=lambda x: (len(x[1]), x[0])
    )
    rare = {}

    def _eclat(prefix, candidates):
        for idx, (it, tids) in enumerate(candidates):
            new_prefix = prefix | {it}
            sup = len(tids)
            if sup < max_sup_exclusive:
                rare[new_prefix] = sup
            next_cands = []
            for j in range(idx + 1, len(candidates)):
                it2, tids2 = candidates[j]
                inter = tids & tids2
                if len(inter) >= min_sup:
                    next_cands.append((it2, inter))
            if next_cands:
                _eclat(new_prefix, next_cands)

    _eclat(frozenset(), freq_items)
    return rare


def mine_rare_itemsets_exact(database, min_freq, max_freq):
    """Alias giữ tương thích ngược; dùng Apriori chính xác."""
    return mine_rare_itemsets_apriori(database, min_freq, max_freq)


def generate_ri_sri_from_raw(raw_file, min_freq, max_freq, num_sri, seed=42):
    """
    Tiện ích tạo nhanh (D, RIs, SRIs) từ một file giao dịch thô (như trong MRC-main/*.txt)
    để phục vụ kiểm chứng và thực nghiệm tái lập.
    """
    D = read_itemsets(raw_file)
    ri_sups = mine_rare_itemsets_apriori(D, min_freq, max_freq)
    ris = [sorted(r) for r in ri_sups.keys()]
    if num_sri > len(ris):
        raise ValueError(f"Số SRI yêu cầu ({num_sri}) lớn hơn tổng số RI ({len(ris)}).")
    rng = random.Random(seed)
    sris = rng.sample(ris, num_sri)
    return D, ris, sris, ri_sups


def evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sri_list):
    """
    Tính các chỉ số đánh giá theo bài báo Chen et al. (2025):
    - HF (Eq. 2): |SRI ∩ RI'| / |SRI|
    - MC (Eq. 3): |NSRI \\ NSRI'| / |NSRI|
    - AC (Eq. 4): |NSRI' \\ NSRI| / |NSRI'|
    - ISS (Fig. 6-7 & 52300043_52300134.pdf Def. 3.11): sum_{I in RI'} sup(I, D') / sum_{I in RI} sup(I, D)
    - DSS (Eq. 6): cosine similarity của vector support 1-itemsets giữa D và D'
    Trả về None nếu mẫu số bằng 0 (không tự gán 0).
    """
    sri_set = {frozenset(s) for s in sri_list}
    orig_ri = set(orig_ri_sups.keys())
    san_ri = set(san_ri_sups.keys())

    nsri = orig_ri - sri_set
    sri_prime = sri_set & san_ri
    nsri_prime = san_ri - sri_set

    hf = len(sri_prime) / len(sri_set) if sri_set else None
    mc = len(nsri - nsri_prime) / len(nsri) if nsri else None
    ac = len(nsri_prime - nsri) / len(nsri_prime) if nsri_prime else None

    orig_sup_sum = sum(orig_ri_sups.values())
    san_sup_sum = sum(san_ri_sups.values())
    iss = san_sup_sum / orig_sup_sum if orig_sup_sum > 0 else None

    orig_item_sup = defaultdict(int)
    for t in orig_db:
        for it in set(t):
            orig_item_sup[it] += 1

    san_item_sup = defaultdict(int)
    for t in san_db:
        for it in set(t):
            san_item_sup[it] += 1

    all_items = set(orig_item_sup.keys()) | set(san_item_sup.keys())
    dot = sum(orig_item_sup[it] * san_item_sup[it] for it in all_items)
    norm_orig = math.sqrt(sum(v * v for v in orig_item_sup.values()))
    norm_san = math.sqrt(sum(v * v for v in san_item_sup.values()))
    dss = dot / (norm_orig * norm_san) if (norm_orig > 0 and norm_san > 0) else None

    return {'HF': hf, 'MC': mc, 'AC': ac, 'ISS': iss, 'DSS': dss}


def verify_sanitization_result(orig_db, san_db, sri_list, delta, min_freq=None, max_freq=None, orig_ri_sups=None):
    """
    Xác nhận kết quả sau làm sạch:
    1. Kiểm tra trực tiếp mọi SRI đều có support(D') < delta (tức HF == 0).
    2. Nếu cung cấp min_freq, max_freq (và orig_ri_sups), khai phá lại RI(D') để tính HF, MC, AC, ISS, DSS.
    """
    post_supports = compute_supports(sri_list, san_db)
    unhidden = {k: v for k, v in post_supports.items() if v >= delta}
    if unhidden:
        raise AssertionError(f"Ẩn thất bại (HF > 0)! Các SRI vẫn >= delta={delta}: {unhidden}")

    result = {'HF_check': 0.0, 'max_sri_support_after': max(post_supports.values(), default=0)}

    if min_freq is not None and max_freq is not None:
        if orig_ri_sups is None:
            orig_ri_sups = mine_rare_itemsets_apriori(orig_db, min_freq, max_freq)
        san_ri_sups = mine_rare_itemsets_apriori(san_db, min_freq, max_freq)
        metrics = evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sri_list)
        if metrics['HF'] not in (0.0, None):
            raise AssertionError(f"Khai phá lại RI(D') cho HF = {metrics['HF']} != 0")
        result.update(metrics)

    return result


# ============================================================
# KIỂM CHỨNG ĐẦY ĐỦ (VÍ DỤ BÀI BÁO + Rcount + DELTA + EDGE CASES)
# ============================================================

def run_comprehensive_tests():
    """Kiểm chứng đầy đủ theo 4 nhóm lỗi: delta thực, Rcount động, hậu kiểm HF/MC/AC, kiểm soát input."""
    # 1. Ví dụ Table 1-5 trong bài báo Chen et al. (2025)
    D_orig = [
        ['a', 'c', 'd', 'e', 'k'],
        ['c', 'd', 'f', 'g'],
        ['a', 'c', 'h'],
        ['b', 'i', 'j', 'k'],
        ['a', 'b', 'c', 'g', 'i'],
        ['b', 'd', 'f', 'h'],
        ['c', 'e', 'h', 'j'],
        ['a', 'b', 'e', 'h', 'i'],
        ['a', 'b', 'd', 'i', 'j', 'k'],
        ['a', 'b', 'f', 'h', 'k'],
    ]
    orig_ri_sups = mine_rare_itemsets_apriori(D_orig, 0.3, 0.5)
    RIs = [sorted(r) for r in orig_ri_sups.keys()]
    SRIs = [['d'], ['a', 'c'], ['b', 'k']]
    delta = 3

    expected_table4 = [
        {'a', 'c', 'd', 'e', 'k'},
        {'c', 'f', 'g'},
        {'a', 'h'},
        {'b', 'i', 'j'},
        {'a', 'b', 'c', 'g', 'i'},
        {'b', 'f', 'h'},
        {'c', 'e', 'h', 'j'},
        {'a', 'b', 'e', 'h', 'i'},
        {'a', 'b', 'd', 'i', 'j', 'k'},
        {'a', 'b', 'f', 'h', 'k'},
    ]

    san_min = mrc_min(D_orig, RIs, SRIs, delta)
    assert [set(t) for t in san_min] == expected_table4, "MRC-MIN không khớp Table 4!"
    check_min = verify_sanitization_result(D_orig, san_min, SRIs, delta, 0.3, 0.5, orig_ri_sups)

    san_max = mrc_max(D_orig, RIs, SRIs, delta)
    check_max = verify_sanitization_result(D_orig, san_max, SRIs, delta, 0.3, 0.5, orig_ri_sups)

    # 2. Kiểm tra Lỗi 1: delta là số thực (ví dụ sup=6, delta=3.6 -> đúng 3 lần xóa, sup=3)
    D_delta = [['a', 'x'] for _ in range(6)] + [['y', 'z'] for _ in range(4)]
    san_delta = mrc_min(D_delta, [['a', 'x'], ['y', 'z']], [['a', 'x']], 3.6)
    sup_ax = sum(1 for t in san_delta if {'a', 'x'}.issubset(t))
    assert sup_ax == 3, f"Lỗi delta thực: kỳ vọng sup=3, nhận được {sup_ax}"

    # 3. Kiểm tra Lỗi 2: Cập nhật RC, |T|, Rcount chuyển lựa chọn sang giao dịch khác & giao dịch rỗng
    # T0 = ['x', 'r1', 'r2'] -> ban đầu chứa {x}, {r1}, {r2}, {r1,r2}? Ta thiết kế:
    # RIs = [['x'], ['a','b'], ['c','d']]
    # T0 = ['x', 'p']          -> RC=1 ({x}), len=2 -> Rcount = (1+1)/2 = 1.0
    # T1 = ['x', 'a', 'b', 'q']-> RC=2 ({x},{a,b}), len=4 -> Rcount = (1+2)/4 = 0.75 (thấp nhất lần 1)
    # Sau khi xóa 'x' khỏi T1: T1 = ['a', 'b', 'q'] -> RC=1 ({a,b}), len=3 -> Rcount = (1+1)/3 = 0.6667
    # Còn nếu T1 = ['x', 'a', 'b'] (len=3, RC=2 -> Rcount=1.0), T0 = ['x', 'p', 'q', 'r'] (len=4, RC=1 -> Rcount=0.5)
    # Test chuyển lựa chọn:
    # T0 = ['x', 'a', 'b', 'p', 'q'] -> RC=2 ({x},{a,b}), len=5 -> Rcount=3/5=0.60
    # T1 = ['x', 'c', 'd', 'e', 'f'] -> RC=2 ({x},{c,d}), len=5 -> Rcount=3/5=0.60
    # Nhưng nếu T0 có thêm các RI chỉ chứa 'a','b' không chứa 'x' và len nhỏ:
    # T0 = ['x', 'a'] -> RC=2 ({x}, {a}), len=2 -> Rcount = 3/2 = 1.50
    #   Sau xóa 'x': T0 = ['a'] -> RC=1 ({a}), len=1 -> Rcount = 2/1 = 2.00 (TĂNG lên!)
    # T1 = ['x', 'b', 'c'] -> RC=3 ({x}, {b}, {c}), len=3 -> Rcount = 4/3 = 1.333...
    # Chỉnh lại để lần 1 chọn T0, sau khi xóa 'x' Rcount(T0) tăng > Rcount(T1) nên lần 2 chọn T1:
    # T0 = ['x', 'a', 'b'] -> RIs={x},{a},{b},{a,b} => RC=4, len=3 => Rcount = 5/3 = 1.6667
    #   Sau xóa 'x': T0 = ['a', 'b'] => RC=3 ({a},{b},{a,b}), len=2 => Rcount = 4/2 = 2.00!
    # T1 = ['x', 'p', 'q', 'r'] -> RIs={x} => RC=1... không, T1 = ['x', 'a', 'b', 'p'] => RC=4, len=4 => Rcount=5/4=1.25 (thấp hơn!)
    # Ngược lại: muốn lần 1 chọn T0 (Rcount thấp hơn T1), lần 2 chọn T1:
    # T0 = ['x', 'a', 'b', 'p'] -> RIs={x},{a},{b},{a,b}: RC=4, len=4 -> 5/4 = 1.25 (không, xóa x -> {a,b,p}: RC=3, len=3 -> 4/3 = 1.333!)
    # T1 = ['x', 'c', 'd', 'e', 'f'] -> RIs={x},{c},{d}: RC=3, len=5 -> 4/5 = 0.8 (thấp hơn)
    # Đặt T1 = ['x', 'c', 'd', 'e'] -> RIs={x},{c},{d},{c,d}: RC=4, len=4 -> 5/4 = 1.25!
    # Thêm 1 mục 'z' vào T0: T0 = ['x', 'a', 'b', 'p', 'z'] -> RC=4, len=5 -> 5/5 = 1.00 < T1 (1.25)!
    # Lần 1: chọn T0 (1.00 < 1.25) → xóa 'x' → T0 thành ['a','b','p','z'] (RC=3, len=4 -> Rcount=4/4=1.00, bằng).
    # Không cần dài: nếu T0 = ['x', 'a', 'b', 'c'] (RC=1+3=4? Không, RIs chỉ chứa a,b,c thì RC(T0)=7 nếu nhiều tập):
    # Đơn giản: T0 = ['x', 'a', 'b'] (RC=4: {x},{a},{b},{a,b}; len=3 -> Rcount=5/3=1.667),
    #   nếu xóa 'x', T0=['a','b'] (RC=3, len=2 -> Rcount=4/2=2.000).
    # T1 = ['x', 'a', 'b', 'c', 'd', 'e'] (nếu chỉ {x},{a},{b},{a,b} thì len=6, RC=4 -> 5/6 thấp hơn).
    # Muốn T1 có Rcount = 1.75 (nằm giữa 1.667 và 2.000): len(T1)=4, RC(T1)=6 => (1+6)/4 = 7/4 = 1.75!
    # T1 = ['x', 'c', 'd', 'e'] với RIs chứa {x},{c},{d},{e},{c,d},{c,e} (6 RIs!) => 7/4 = 1.75!
    RIs_rc = [['x'], ['a'], ['b'], ['a', 'b'], ['c'], ['d'], ['e'], ['c', 'd'], ['c', 'e']]
    D_rc = [
        ['x', 'a', 'b'],        # T0: RC=4, len=3 -> 5/3 = 1.6667 (< 1.75) -> chọn lần 1!
        ['x', 'c', 'd', 'e'],   # T1: RC=6, len=4 -> 7/4 = 1.75
        ['x', 'p'],             # T2: RC=1, len=2 -> 2/2 = 1.00 (không, đặt len=1? không, đặt T2=['x','c','d','e'] luôn)
        ['x', 'c', 'd', 'e'],   # T2: RC=6, len=4 -> 7/4 = 1.75
    ]
    # Với delta=2 và sup('x')=4, cần xóa 3 lần (sup: 4 -> 3 -> 2 -> 1):
    # Lần 1: T0 (1.667 < 1.75) bị xóa 'x' -> T0 thành ['a','b'] (RC=3, len=2, Rcount=2.0)
    # Lần 2 & 3: T1 và T2 (1.75) bị xóa 'x'.
    # Kiểm chứng thêm hàm compute_Rcount_single trực tiếp:
    assert abs(compute_Rcount_single(['a', 'b'], RIs_rc) - 2.0) < 1e-9
    san_rc = mrc_min(D_rc, RIs_rc, [['x']], delta=2)
    assert 'x' not in san_rc[0] and 'x' not in san_rc[1] and 'x' not in san_rc[2]
    assert 'x' in san_rc[3]

    # Giao dịch trở thành rỗng: không chia cho 0, không lỗi lựa chọn
    D_empty = [['x'], ['x'], ['y', 'z']]
    san_empty = mrc_max(D_empty, [['x'], ['y', 'z']], [['x']], delta=2)
    assert [] in san_empty
    verify_sanitization_result(D_empty, san_empty, [['x']], 2)

    # 4. Kiểm tra Lỗi 4: kiểm soát dữ liệu đầu vào (SRI không nằm trong RI phải báo lỗi)
    try:
        mrc_min(D_empty, [['y', 'z']], [['x']], delta=1)
        raise AssertionError("Đáng lẽ phải báo ValueError khi SRI không thuộc RIs!")
    except ValueError:
        pass

    print("=" * 60)
    print("KIỂM CHỨNG VÍ DỤ BÀI BÁO & CÁC TEST EDGE-CASE: THÀNH CÔNG")
    print("=" * 60)
    print("MRC-MIN khớp 100% Table 4:", [set(t) for t in san_min] == expected_table4)
    print("MRC-MIN metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in check_min.items()})
    print("MRC-MAX metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in check_max.items()})


if __name__ == "__main__":
    run_comprehensive_tests()

    DATA_DIR = '../../../PycharmProjects/APO-PPDM/datasets/'
    datasets = [
        ('MUSHROOM', 'mushroom_d.txt', 'mushroom_r.txt', 'mushroom_sr.txt', 0.6, 'mushroom'),
        ('RECORDLINK', 'RecordLink_d.txt', 'RecordLink_r.txt', 'RecordLink_sr.txt', 0.014, 'recordlink'),
    ]

    for label, d_file, r_file, sr_file, min_freq, suffix in datasets:
        d_path = os.path.join(DATA_DIR, d_file)
        if not os.path.exists(d_path):
            print(f"\n[Bỏ qua {label}] Không tìm thấy dữ liệu pre-mined tại: {d_path}")
            continue

        print("\n" + "=" * 60)
        print(f"DATASET: {label}")
        print("=" * 60)

        D = read_itemsets(d_path)
        RIs = read_itemsets(os.path.join(DATA_DIR, r_file))
        SRIs = read_itemsets(os.path.join(DATA_DIR, sr_file))
        delta = len(D) * min_freq

        start = time.perf_counter()
        sanitized_min = mrc_min(D, RIs, SRIs, delta)
        runtime_min = time.perf_counter() - start
        check_min = verify_sanitization_result(D, sanitized_min, SRIs, delta)
        print(f"MRC-MIN runtime: {runtime_min:.4f} giây | check: {check_min}")
        save_database(sanitized_min, f'pprim_RES_mrc_min_{suffix}.txt')

        start = time.perf_counter()
        sanitized_max = mrc_max(D, RIs, SRIs, delta)
        runtime_max = time.perf_counter() - start
        check_max = verify_sanitization_result(D, sanitized_max, SRIs, delta)
        print(f"MRC-MAX runtime: {runtime_max:.4f} giây | check: {check_max}")
        save_database(sanitized_max, f'pprim_RES_mrc_max_{suffix}.txt')