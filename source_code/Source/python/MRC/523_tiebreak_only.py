"""
523_tiebreak_only.py — (đổi tên từ verify_523_baseline_vs_optimized.py)

Tái hiện đúng MRC-MIN và MRC-MAX (sửa đủ 6 lỗi code GitHub) + CÓ phá hòa tất định,
KHÔNG tối ưu cấu trúc dữ liệu (không dùng frozenset, không dùng set cho index_table,
không kiểm tra bất biến _assert_index_consistency).

Vị trí trong ma trận đối chiếu 2x2 của thư mục MRC/:
  ┌───────────────────────────┬──────────────────────┬──────────────────────────┐
  │ File                      │ Phá hòa tất định?    │ Tối ưu cấu trúc dữ liệu? │
  ├───────────────────────────┼──────────────────────┼──────────────────────────┤
  │ 523_repro.py              │ KHÔNG                │ KHÔNG                    │
  │ 523_tiebreak_only.py (này)│ CÓ                   │ KHÔNG                    │
  │ 523_optstruct_only.py     │ KHÔNG                │ CÓ                       │
  │ 52300043_52300134.py      │ CÓ                   │ CÓ                       │
  └───────────────────────────┴──────────────────────┴──────────────────────────┘

Cũng giữ lại script đối chiếu 3 chiều (GitHub vs 523_tiebreak_only vs 523_optimized)
và kiểm tra bất biến đầu ra trùng khớp giữa 523_tiebreak_only và 523_optimized.
"""

from collections import defaultdict
import importlib.util
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MRC_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_datasets")
ORIG_CODE_DIR = os.path.join(BASE_DIR, "Source", "original_paper_code")
FROZEN_DIR = os.path.join(BASE_DIR, "data", "reconstructed_datasets")


def load_523_optimized():
    spec = importlib.util.spec_from_file_location(
        "reimpl", os.path.join(MRC_DIR, "52300043_52300134.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_github_func(filename):
    path = os.path.join(ORIG_CODE_DIR, filename)
    with open(path, "r", encoding="utf-8") as fp:
        src = fp.read().split("D1 = read_itemsets")[0]
    ns = {}
    exec(src, ns)
    return ns["lt_max"]


# ============================================================
# 523_tiebreak_only: SỬA 6 LỖI + PHÁ HÒA TẤT ĐỊNH, KHÔNG TỐI ƯU CẤU TRÚC DỮ LIỆU
# ============================================================

def tiebreak_calculate_Icount_MRC_MIN(rare_itemsets):
    """MRC-MIN: đếm số lần mỗi item xuất hiện trong TẤT CẢ RIs (không dùng frozenset)."""
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        for item in dict.fromkeys(itemset):
            icount[item] += 1
    return icount


def tiebreak_calculate_Icount_MRC_MAX(rare_itemsets, sensitive_rare_itemsets):
    """MRC-MAX: đếm trên NSRIs = RIs \\ SRIs (không dùng frozenset)."""
    sri_sigs = {tuple(sorted(s)) for s in sensitive_rare_itemsets}
    icount = defaultdict(int)
    for itemset in rare_itemsets:
        if tuple(sorted(itemset)) not in sri_sigs:
            for item in dict.fromkeys(itemset):
                icount[item] += 1
    return icount


def baseline_compute_Rcount_single(transaction, rare_itemsets):
    if not transaction:
        return 0.0
    rc = 0
    for rare_itemset in rare_itemsets:
        if set(rare_itemset).issubset(set(transaction)):
            rc += 1
    return (1 + rc) / len(transaction)


def baseline_precompute_rare_counts(database, rare_itemsets):
    rare_counts = defaultdict(float)
    for idx, transaction in enumerate(database):
        rare_counts[idx] = baseline_compute_Rcount_single(transaction, rare_itemsets)
    return rare_counts


def baseline_compute_supports(sensitive_rare_itemsets, database):
    supports = {}
    for sri in sensitive_rare_itemsets:
        sup = 0
        for trans in database:
            if set(sri).issubset(set(trans)):
                sup += 1
        supports[tuple(sri)] = sup
    return supports


def baseline_build_index_table(database, sensitive_rare_itemsets):
    index_table = {}
    for sri in sensitive_rare_itemsets:
        index_table[tuple(sri)] = [
            idx for idx, trans in enumerate(database) if set(sri).issubset(set(trans))
        ]
    return index_table


def select_victim_transaction_tiebreak(candidate_indices, rare_counts):
    """Phá hòa tất định: nếu cùng rare_counts, chọn index nhỏ nhất."""
    return min(candidate_indices, key=lambda idx: (rare_counts[idx], idx))


def run_523_tiebreak_only(opt_mod, database, rare_itemsets, sensitive_rare_itemsets, delta, mode, strict_validation=True):
    sanitized_db, unique_ris, unique_sris, _ = opt_mod.validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=strict_validation
    )

    if mode == "min":
        icount = tiebreak_calculate_Icount_MRC_MIN(unique_ris)
    elif mode == "max":
        icount = tiebreak_calculate_Icount_MRC_MAX(unique_ris, unique_sris)
    else:
        raise ValueError(mode)

    rare_counts = baseline_precompute_rare_counts(sanitized_db, unique_ris)
    index_table = baseline_build_index_table(sanitized_db, unique_sris)
    supports = baseline_compute_supports(unique_sris, sanitized_db)

    for sri in unique_sris:
        sri_key = tuple(sri)
        while supports[sri_key] >= delta:
            candidates = index_table[sri_key]
            if not candidates:
                break

            victim_idx = select_victim_transaction_tiebreak(candidates, rare_counts)
            victim_trans = sanitized_db[victim_idx]

            # Phá hòa tất định theo (icount, item)
            if mode == "min":
                victim_item = min(sri, key=lambda it: (icount.get(it, 0), it))
            else:
                victim_item = max(sri, key=lambda it: (icount.get(it, 0), it))

            if victim_item not in victim_trans:
                candidates.remove(victim_idx)
                supports[sri_key] = len(candidates)
                continue

            victim_trans.remove(victim_item)
            rare_counts[victim_idx] = baseline_compute_Rcount_single(victim_trans, unique_ris)

            # Duyệt list + pop(m) (chưa tối ưu cấu trúc dữ liệu)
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
    return run_523_tiebreak_only(
        load_523_optimized(), database, rare_itemsets, sensitive_rare_itemsets, delta, "min", strict_validation
    )


def mrc_max(database, rare_itemsets, sensitive_rare_itemsets, delta, strict_validation=True):
    return run_523_tiebreak_only(
        load_523_optimized(), database, rare_itemsets, sensitive_rare_itemsets, delta, "max", strict_validation
    )


def compute_full_metrics(opt_mod, orig_db, san_db, orig_ri_sups, sri_list, min_freq, max_freq):
    san_ri_sups = opt_mod.mine_rare_itemsets_apriori(san_db, min_freq, max_freq)
    met = opt_mod.evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sri_list)

    sri_set = {frozenset(s) for s in sri_list}
    orig_ri = set(orig_ri_sups.keys())
    san_ri = set(san_ri_sups.keys())
    nsri = orig_ri - sri_set
    nsri_prime = san_ri - sri_set

    edit_count = sum(len(t_o) - len(t_s) for t_o, t_s in zip(orig_db, san_db))
    modified_tx = sum(1 for t_o, t_s in zip(orig_db, san_db) if len(t_o) != len(t_s) or set(t_o) != set(t_s))
    modified_tx_pct = (modified_tx / len(orig_db) * 100.0) if orig_db else 0.0

    met["edit_count"] = edit_count
    met["modified_tx"] = modified_tx
    met["modified_tx_pct"] = modified_tx_pct
    met["lost_nsri"] = len(nsri - nsri_prime)
    met["artificial_ri"] = len(nsri_prime - nsri)
    met["unhidden_sri"] = len(sri_set & san_ri)
    met["orig_ri_count"] = len(orig_ri)
    met["san_ri_count"] = len(san_ri)
    return met


def run_table1_4_comparison(opt_mod, gh_min, gh_max):
    D_orig = [
        ["a", "c", "d", "e", "k"],
        ["c", "d", "f", "g"],
        ["a", "c", "h"],
        ["b", "i", "j", "k"],
        ["a", "b", "c", "g", "i"],
        ["b", "d", "f", "h"],
        ["c", "e", "h", "j"],
        ["a", "b", "e", "h", "i"],
        ["a", "b", "d", "i", "j", "k"],
        ["a", "b", "f", "h", "k"],
    ]
    orig_ri_sups = opt_mod.mine_rare_itemsets_apriori(D_orig, 0.3, 0.5)
    RIs = [sorted(r) for r in orig_ri_sups.keys()]
    SRIs = [["d"], ["a", "c"], ["b", "k"]]
    expected_table4 = [
        {"a", "c", "d", "e", "k"},
        {"c", "f", "g"},
        {"a", "h"},
        {"b", "i", "j"},
        {"a", "b", "c", "g", "i"},
        {"b", "f", "h"},
        {"c", "e", "h", "j"},
        {"a", "b", "e", "h", "i"},
        {"a", "b", "d", "i", "j", "k"},
        {"a", "b", "f", "h", "k"},
    ]

    print("=== TABLE 1-4 (baibao.pdf, delta=3, [0.3, 0.5)) ===")
    table_rows = []
    for mode, m_label, gh_fn, opt_fn in [
        ("min", "MRC-MIN", gh_min, opt_mod.mrc_min),
        ("max", "MRC-MAX", gh_max, opt_mod.mrc_max),
    ]:
        for ver, san in [
            ("GitHub", gh_fn([t.copy() for t in D_orig], RIs, SRIs, 3)),
            ("523_tiebreak_only", run_523_tiebreak_only(opt_mod, D_orig, RIs, SRIs, 3, mode)),
            ("523_optimized", opt_fn(D_orig, RIs, SRIs, 3)),
        ]:
            met = compute_full_metrics(opt_mod, D_orig, san, orig_ri_sups, SRIs, 0.3, 0.5)
            match_t4 = ([set(t) for t in san] == expected_table4) if mode == "min" else None
            met["version"] = ver
            met["algo"] = m_label
            met["match_table4"] = match_t4
            table_rows.append(met)
            print(
                f"  {m_label} | {ver:17s} | match_T4={str(match_t4):5s} | "
                f"HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} "
                f"ISS={met['ISS']:.4f} DSS={met['DSS']:.4f} | "
                f"edits={met['edit_count']} mod_tx={met['modified_tx']} "
                f"lost={met['lost_nsri']} art={met['artificial_ri']}"
            )
    return table_rows


def benchmark_datasets(target_names=None, out_filename="full_3way_6datasets.json"):
    opt_mod = load_523_optimized()
    gh_min = load_github_func("MY_MIN.py")
    gh_max = load_github_func("MY_MAX.py")

    table_rows = run_table1_4_comparison(opt_mod, gh_min, gh_max)

    configs = [
        ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_d.txt",   "Foodmart_r.txt",   "Foodmart_sr_seed0.txt",   0.003, 0.006),
        ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_d.txt",  "Mushrooms_r.txt",  "Mushrooms_sr_seed0.txt",  0.45,  0.65),
        ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_d.txt",     "Retail_r.txt",     "Retail_sr_seed0.txt",     0.005, 0.01),
        ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01,  0.02),
        ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
        ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012),
    ]

    if target_names:
        configs = [c for c in configs if c[0] in target_names]

    all_results = []
    print("\n=== 6 DATASETS FULL 3-WAY COMPARISON (seed0) ===")
    for name, folder, df, rf, srf, mf, nf in configs:
        base = os.path.join(FROZEN_DIR, folder)
        D = opt_mod.read_itemsets(os.path.join(base, df))
        RIs = opt_mod.read_itemsets(os.path.join(base, rf))
        SRIs = opt_mod.read_itemsets(os.path.join(base, srf))
        delta = len(D) * mf
        orig_ri_sups = opt_mod.mine_rare_itemsets_apriori(D, mf, nf)

        for mode, m_label, gh_fn, opt_fn in [
            ("min", "MRC-MIN", gh_min, opt_mod.mrc_min),
            ("max", "MRC-MAX", gh_max, opt_mod.mrc_max),
        ]:
            t0 = time.perf_counter()
            san_gh = gh_fn([t.copy() for t in D], RIs, SRIs, delta)
            t_gh = time.perf_counter() - t0
            met_gh = compute_full_metrics(opt_mod, D, san_gh, orig_ri_sups, SRIs, mf, nf)
            met_gh["runtime"] = t_gh

            t0 = time.perf_counter()
            san_base = run_523_tiebreak_only(opt_mod, D, RIs, SRIs, delta, mode)
            t_base = time.perf_counter() - t0
            met_base = compute_full_metrics(opt_mod, D, san_base, orig_ri_sups, SRIs, mf, nf)
            met_base["runtime"] = t_base

            t0 = time.perf_counter()
            san_opt = opt_fn(D, RIs, SRIs, delta)
            t_opt = time.perf_counter() - t0
            met_opt = compute_full_metrics(opt_mod, D, san_opt, orig_ri_sups, SRIs, mf, nf)
            met_opt["runtime"] = t_opt

            max_diff = max(abs(met_base[k] - met_opt[k]) for k in ("HF", "MC", "AC", "ISS", "DSS"))
            assert max_diff < 1e-9, f"{name} {m_label}: metrics differ by {max_diff}"
            assert san_base == san_opt, f"{name} {m_label}: sanitized DB differs!"

            row = {
                "dataset": name,
                "algo": m_label,
                "n_tx": len(D),
                "n_ri": len(RIs),
                "n_sri": len(SRIs),
                "delta": delta,
                "GitHub": met_gh,
                "523_tiebreak_only": met_base,
                "523_optimized": met_opt,
                "speedup_opt_vs_base": t_base / t_opt if t_opt > 0 else 0.0,
                "speedup_opt_vs_gh": t_gh / t_opt if t_opt > 0 else 0.0,
                "max_metric_diff_base_vs_opt": max_diff,
            }
            all_results.append(row)

            for ver, m in [("GitHub", met_gh), ("523_tb", met_base), ("523_opt", met_opt)]:
                print(
                    f"  {name:10s} {m_label} | {ver:8s} | "
                    f"HF={m['HF']:.4f} MC={m['MC']:.4f} AC={m['AC']:.4f} "
                    f"ISS={m['ISS']:.4f} DSS={m['DSS']:.4f} | "
                    f"edits={m['edit_count']} mod_tx={m['modified_tx']}({m['modified_tx_pct']:.2f}%) "
                    f"lost={m['lost_nsri']} art={m['artificial_ri']} | t={m['runtime']:.2f}s"
                )
            print(f"    --> opt/tb={row['speedup_opt_vs_base']:.2f}x | opt/gh={row['speedup_opt_vs_gh']:.2f}x | diff(tb,opt)={max_diff:.1e}")

    out_path = os.path.join(FROZEN_DIR, out_filename)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump({"table1_4": table_rows, "datasets": all_results}, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved full comparison to: {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        out_name = f"full_3way_{'_'.join(args)}.json"
        benchmark_datasets(target_names=set(args), out_filename=out_name)
    else:
        benchmark_datasets()
