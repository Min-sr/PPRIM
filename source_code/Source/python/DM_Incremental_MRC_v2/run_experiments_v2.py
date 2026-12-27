"""
Chạy thực nghiệm toàn diện phiên bản v2 (DM_Incremental_MRC_v2/):
  1. Kiểm chứng Table 1-4 (DM-MRC v2 Score/Pareto + Incremental v2 + DM-Incremental v2).
  2. Chạy DM-MRC v2 trên cả 6 bộ dữ liệu đóng băng (V0, v2_Score default, v2_Score tuned từ grid search,
     v2_Score near_delta, v2_Pareto).
  3. Chạy trên cấu hình SRI dài >= 2 (Foodmart_ge2, Chainstore_ge2) để kiểm chứng Cải tiến 3.
  4. Chạy Incremental v2 & DM-Incremental v2 với ΔD ∈ {1%, 5%, 10%} trên 6 bộ dữ liệu.
Lưu kết quả vào DM_Incremental_MRC_v2/results_v2/.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dm_incremental_mrc_v2 import (
    apply_delta_dm_mrc_v2,
    dm_incremental_mrc_v2,
    init_dm_incremental_state_v2,
)
from dm_mrc_v2 import dm_mrc_pareto_v2, dm_mrc_score_v2
from incremental_mrc_v2 import apply_delta_mrc_v2, init_incremental_state_v2, incremental_mrc_v2
from mrc_core_v2 import (
    FROZEN_DIR,
    compute_full_metrics,
    mine_rare_itemsets_apriori,
    mrc_min_baseline,
    read_itemsets,
)

SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(SOURCE_ROOT, "results", "python_v2")
VARIANTS_DIR = os.path.join(FROZEN_DIR, "sri_variants")

DATASET_CONFIGS = [
    ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_d.txt",   "Foodmart_r.txt",   "Foodmart_sr_seed0.txt",   0.003, 0.006),
    ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_d.txt",  "Mushrooms_r.txt",  "Mushrooms_sr_seed0.txt",  0.45,  0.65),
    ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_d.txt",     "Retail_r.txt",     "Retail_sr_seed0.txt",     0.005, 0.01),
    ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01,  0.02),
    ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
    ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012),
]


def _load_best_grid_weights(default=(2.0, 1.0, 0.5, 1.0)):
    for fn in ("grid_search_RecordLink_near_delta.json", "grid_search_RecordLink_rare_active.json"):
        p = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(p):
            data = json.load(open(p, encoding="utf-8"))
            if data.get("top5"):
                t = data["top5"][0]
                return (t["alpha"], t["beta"], t["gamma"], t["lam"])
    return default


def verify_table1_4_v2():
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
    orig_ri = mine_rare_itemsets_apriori(D_orig, 0.3, 0.5)
    RIs = [sorted(r) for r in orig_ri.keys()]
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

    print("=" * 80)
    print("1. KIỂM CHỨNG TABLE 1-4 (v2)")
    print("=" * 80)

    for label, fn in [
        ("v2_Score_rare_active", lambda: dm_mrc_score_v2(D_orig, RIs, SRIs, delta, f_border_mode="rare_active")),
        ("v2_Score_near_delta",  lambda: dm_mrc_score_v2(D_orig, RIs, SRIs, delta, f_border_mode="near_delta")),
        ("v2_Pareto_rare_active",lambda: dm_mrc_pareto_v2(D_orig, RIs, SRIs, delta, f_border_mode="rare_active")),
    ]:
        san = fn()
        ok = [set(t) for t in san] == expected_table4
        met = compute_full_metrics(D_orig, san, orig_ri, SRIs, 0.3, 0.5, delta=delta)
        assert ok and met["HF"] == 0.0
        print(
            f"  {label:24s} | match_T4={ok} | HF={met['HF']:.4f} MC={met['MC']:.4f} "
            f"AC={met['AC']:.4f} ISS={met['ISS']:.4f} DSS={met['DSS']:.4f} edits={met['edit_count']}"
        )

    D_plus_1 = D_orig + [['e', 'f', 'g']]
    full_1 = mrc_min_baseline(D_plus_1, RIs, SRIs, delta)
    st_inc, _ = init_incremental_state_v2(D_orig, RIs, SRIs, delta, mode="min")
    st_inc, san_inc_1, _ = incremental_mrc_v2(D_orig, D_plus_1, RIs, SRIs, delta, state=st_inc, ri_strategy="static")
    assert san_inc_1 == full_1

    st_dm, _ = init_dm_incremental_state_v2(D_orig, RIs, SRIs, delta, mode="score")
    st_dm, san_dm_1, _ = dm_incremental_mrc_v2(D_orig, D_plus_1, RIs, SRIs, delta, state=st_dm, mode="score", ri_strategy="static")
    assert san_dm_1 == dm_mrc_score_v2(D_plus_1, RIs, SRIs, delta)
    print("  Incremental v2 & DM-Incremental v2 (Table 1-4 + T11): exact_match_full=True")


def run_dm_v2_6datasets(target_names=None):
    a_best, b_best, g_best, l_best = _load_best_grid_weights()
    print("\n" + "=" * 80)
    print(f"2. CHẠY DM-MRC v2 TRÊN 6 BỘ ĐÓNG BĂNG (tuned=({a_best},{b_best},{g_best},{l_best}))")
    print("=" * 80)
    rows = []
    for name, folder, df, rf, srf, mf, nf in DATASET_CONFIGS:
        if target_names and name not in target_names:
            continue
        base = os.path.join(FROZEN_DIR, folder)
        D = read_itemsets(os.path.join(base, df))
        RIs = read_itemsets(os.path.join(base, rf))
        SRIs = read_itemsets(os.path.join(base, srf))
        delta = len(D) * mf
        orig_ri = mine_rare_itemsets_apriori(D, mf, nf)

        print(f"\n[{name}] |D|={len(D)}, |RI|={len(RIs)}, |SRI|={len(SRIs)}, delta={delta:.2f}")
        variants = [
            ("v2_Score_rare_active", lambda: dm_mrc_score_v2(D, RIs, SRIs, delta, f_border_mode="rare_active")),
            ("v2_Score_near_delta",  lambda: dm_mrc_score_v2(D, RIs, SRIs, delta, f_border_mode="near_delta")),
            ("v2_Score_tuned",       lambda: dm_mrc_score_v2(D, RIs, SRIs, delta, alpha=a_best, beta=b_best, gamma=g_best, lam=l_best, f_border_mode="near_delta")),
            ("v2_Pareto_rare_active",lambda: dm_mrc_pareto_v2(D, RIs, SRIs, delta, f_border_mode="rare_active")),
        ]
        for tag, fn in variants:
            t0 = time.perf_counter()
            san = fn()
            dt = time.perf_counter() - t0
            met = compute_full_metrics(D, san, orig_ri, SRIs, mf, nf, delta=delta)
            assert met["HF"] == 0.0 and met["all_below_delta"]
            rec = {"dataset": name, "variant": tag, "runtime": dt, **met}
            rows.append(rec)
            print(
                f"  {tag:22s} | HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} "
                f"ISS={met['ISS']:.4f} DSS={met['DSS']:.4f} | edits={met['edit_count']:5d} mod_tx={met['modified_tx']:5d} | t={dt:5.2f}s"
            )
    return rows


def run_sri_len_ge2_experiments(target_names=None):
    """Cải tiến 3: chạy V0 vs DM-MRC v1/v2 trên các bộ có SRI dài >= 2 (Foodmart_ge2, Chainstore_ge2)."""
    a_best, b_best, g_best, l_best = _load_best_grid_weights()
    specs = [
        ("Foodmart_ge2",   0.0005, 0.0015, "Foodmart_ge2_lenge2_k10_seed0.txt"),
        ("Chainstore_ge2", 0.001,  0.003,  "Chainstore_ge2_lenge2_k10_seed0.txt"),
    ]
    print("\n" + "=" * 80)
    print("3. THỰC NGHIỆM SRI DÀI >= 2 (Foodmart_ge2, Chainstore_ge2)")
    print("=" * 80)
    rows = []
    for name, mf, nf, sr_file in specs:
        if target_names and name not in target_names:
            continue
        ds_dir = os.path.join(VARIANTS_DIR, name)
        d_path = os.path.join(ds_dir, f"{name}_d.txt")
        r_path = os.path.join(ds_dir, f"{name}_r.txt")
        sr_path = os.path.join(ds_dir, sr_file)
        if not os.path.exists(sr_path):
            print(f"  [Skip {name}] Chưa có {sr_path}, chạy build_sri_variants.py trước.")
            continue

        D = read_itemsets(d_path)
        RIs = read_itemsets(r_path)
        SRIs = read_itemsets(sr_path)
        delta = len(D) * mf
        orig_ri = mine_rare_itemsets_apriori(D, mf, nf)
        print(f"\n[{name}] |D|={len(D)}, |RI|={len(RIs)}, |SRI|={len(SRIs)} (min_len={min(len(s) for s in SRIs)})")

        for tag, fn in [
            ("V0_MRC_orig",          lambda: mrc_min_baseline(D, RIs, SRIs, delta)),
            ("v2_Score_rare_active", lambda: dm_mrc_score_v2(D, RIs, SRIs, delta, f_border_mode="rare_active")),
            ("v2_Score_tuned",       lambda: dm_mrc_score_v2(D, RIs, SRIs, delta, alpha=a_best, beta=b_best, gamma=g_best, lam=l_best, f_border_mode="near_delta")),
            ("v2_Pareto_rare_active",lambda: dm_mrc_pareto_v2(D, RIs, SRIs, delta, f_border_mode="rare_active")),
        ]:
            t0 = time.perf_counter()
            san = fn()
            dt = time.perf_counter() - t0
            met = compute_full_metrics(D, san, orig_ri, SRIs, mf, nf, delta=delta)
            assert met["HF"] == 0.0 and met["all_below_delta"]
            rec = {"dataset": name, "variant": tag, "runtime": dt, **met}
            rows.append(rec)
            print(
                f"  {tag:22s} | HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} "
                f"ISS={met['ISS']:.4f} DSS={met['DSS']:.4f} | edits={met['edit_count']:4d} mod_tx={met['modified_tx']:4d} | t={dt:5.2f}s"
            )
    return rows


def run_incremental_v2_6datasets(target_names=None, ratios=(0.01, 0.05, 0.10)):
    a_best, b_best, g_best, l_best = _load_best_grid_weights()
    print("\n" + "=" * 80)
    print("4. THỰC NGHIỆM INCREMENTAL MRC v2 & DM-INCREMENTAL v2 (6 BỘ)")
    print("=" * 80)
    rows = []
    for name, folder, df, rf, srf, mf, nf in DATASET_CONFIGS:
        if target_names and name not in target_names:
            continue
        base = os.path.join(FROZEN_DIR, folder)
        D_full = read_itemsets(os.path.join(base, df))
        SRIs = read_itemsets(os.path.join(base, srf))
        orig_ri_full = mine_rare_itemsets_apriori(D_full, mf, nf)
        RIs_full = [sorted(r) for r in orig_ri_full.keys()]

        for r in ratios:
            n_delta = max(1, int(round(len(D_full) * r)))
            D_base = D_full[:-n_delta]
            delta_txs = D_full[-n_delta:]
            delta_base = len(D_base) * mf
            delta_full = len(D_full) * mf

            orig_ri_base = mine_rare_itemsets_apriori(D_base, mf, nf)
            RIs_union = [sorted(x) for x in (set(orig_ri_base.keys()) | set(orig_ri_full.keys()))]

            t0 = time.perf_counter()
            san_full = mrc_min_baseline(D_full, RIs_full, SRIs, delta_full)
            t_full = time.perf_counter() - t0
            met_full = compute_full_metrics(D_full, san_full, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            st_inc, _ = init_incremental_state_v2(
                D_base, RIs_union, SRIs, delta_base, mode="min", min_freq=mf, max_freq=nf, strict_validation=False
            )
            t0 = time.perf_counter()
            st_inc, san_inc, inc_stats = apply_delta_mrc_v2(
                st_inc, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="hybrid", remining_threshold=0.05
            )
            t_inc = time.perf_counter() - t0
            met_inc = compute_full_metrics(D_full, san_inc, orig_ri_full, SRIs, mf, nf, delta=delta_full)
            assert met_inc["HF"] == 0.0 and met_inc["all_below_delta"]

            st_dm, _ = init_dm_incremental_state_v2(
                D_base, RIs_union, SRIs, delta_base, mode="score",
                alpha=a_best, beta=b_best, gamma=g_best, lam=l_best,
                f_border_mode="near_delta", min_freq=mf, max_freq=nf, strict_validation=False,
            )
            t0 = time.perf_counter()
            st_dm, san_dm_inc, dm_stats = apply_delta_dm_mrc_v2(
                st_dm, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="hybrid", remining_threshold=0.05
            )
            t_dm_inc = time.perf_counter() - t0
            met_dm_inc = compute_full_metrics(D_full, san_dm_inc, orig_ri_full, SRIs, mf, nf, delta=delta_full)
            assert met_dm_inc["HF"] == 0.0 and met_dm_inc["all_below_delta"]

            rec = {
                "dataset": name,
                "delta_ratio": r,
                "t_full": t_full,
                "t_inc": t_inc,
                "t_dm_inc": t_dm_inc,
                "speedup_inc": t_full / t_inc if t_inc > 0 else 0.0,
                "speedup_dm_inc": t_full / t_dm_inc if t_dm_inc > 0 else 0.0,
                "met_full": met_full,
                "met_inc": met_inc,
                "met_dm_inc": met_dm_inc,
                "inc_remined": inc_stats["remined"],
                "dm_remined": dm_stats["remined"],
            }
            rows.append(rec)
            print(
                f"  {name:10s} | ΔD={int(r*100):2d}% | T_full={t_full:5.2f}s | "
                f"T_inc={t_inc:5.2f}s ({rec['speedup_inc']:5.1f}x, remine={inc_stats['remined']}) | "
                f"T_dm_inc={t_dm_inc:5.2f}s ({rec['speedup_dm_inc']:5.1f}x) | "
                f"MC={met_full['MC']:.4f}/{met_inc['MC']:.4f}/{met_dm_inc['MC']:.4f} | "
                f"edits={met_full['edit_count']}/{met_inc['edit_count']}/{met_dm_inc['edit_count']}"
            )
    return rows


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    args = sys.argv[1:]
    verify_table1_4_v2()
    if "--table-only" in args:
        sys.exit(0)

    targets = set(a for a in args if not a.startswith("--")) or None
    dm_rows = run_dm_v2_6datasets(targets)
    ge2_rows = run_sri_len_ge2_experiments(targets)
    inc_rows = run_incremental_v2_6datasets(targets)

    suffix = "_".join(sorted(targets)) if targets else "all6"
    out_path = os.path.join(RESULTS_DIR, f"dm_mrc_v2_{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(
            {"dm_mrc_v2": dm_rows, "sri_ge2": ge2_rows, "incremental_v2": inc_rows},
            fp, indent=2, ensure_ascii=False,
        )
    print(f"\nĐã lưu kết quả v2 tại: {out_path}")
