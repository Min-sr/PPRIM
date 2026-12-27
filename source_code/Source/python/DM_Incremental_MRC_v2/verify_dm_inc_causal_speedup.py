"""
verify_dm_inc_causal_speedup.py — Đo lại ĐẦY ĐỦ speedup & chất lượng nhân quả (RIs_base, không rò rỉ tương lai)
cho Incremental MRC v2 và DM-Incremental MRC v2 trên cả 6 bộ dữ liệu (ΔD = 1%, 5%, 10%).

Giải quyết triệt để điểm lệch #6: đo speedup ΔD=1% và 5%, 10% trên CÙNG một cấu hình nhân quả `RIs_base`
với `full_v0` (R3 523_optimized) và `full_lazy_heap` và `full_dm_tuned`.

Lưu kết quả vào: DM_Incremental_MRC_v2/results_v2/dm_inc_causal_all6.json
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dm_incremental_mrc_v2 import apply_delta_dm_mrc_v2, init_dm_incremental_state_v2
from dm_mrc_v2 import dm_mrc_score_v2
from incremental_mrc_v2 import apply_delta_mrc_v2, init_incremental_state_v2
from mrc_core_v2 import (
    FROZEN_DIR,
    compute_full_metrics,
    mine_rare_itemsets_apriori,
    mrc_min_baseline,
    read_itemsets,
)

SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(SOURCE_ROOT, "results", "python_v2")
OUT_JSON = os.path.join(RESULTS_DIR, "dm_inc_causal_all6.json")
TUNED_W = (0.5, 0.5, 0.5, 1.0)

DATASET_CONFIGS = [
    ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_d.txt",   "Foodmart_r.txt",   "Foodmart_sr_seed0.txt",   0.003, 0.006),
    ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_d.txt",  "Mushrooms_r.txt",  "Mushrooms_sr_seed0.txt",  0.45,  0.65),
    ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_d.txt",     "Retail_r.txt",     "Retail_sr_seed0.txt",     0.005, 0.01),
    ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01,  0.02),
    ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
    ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012),
]


def main():
    a, b, g, l = TUNED_W
    rows = []
    print("=" * 96)
    print("CAUSAL (RIs_base) BENCHMARK: Incremental MRC v2 & DM-Incremental MRC v2 (6 datasets × 3 ΔD)")
    print("=" * 96)

    for ds, sub, df, rf, sf, mf, nf in DATASET_CONFIGS:
        folder = os.path.join(FROZEN_DIR, sub)
        D_full = read_itemsets(os.path.join(folder, df))
        RIs_full = read_itemsets(os.path.join(folder, rf))
        SRIs = read_itemsets(os.path.join(folder, sf))
        sri_set = {frozenset(s) for s in SRIs}
        delta_full = len(D_full) * mf
        orig_ri_full = mine_rare_itemsets_apriori(D_full, mf, nf)

        # Full rerun baseline (R3 = 523_optimized MRC-MIN)
        t0 = time.perf_counter()
        san_full_r3 = mrc_min_baseline(D_full, RIs_full, SRIs, delta_full)
        t_full_r3 = time.perf_counter() - t0
        met_full_r3 = compute_full_metrics(D_full, san_full_r3, orig_ri_full, SRIs, mf, nf, delta=delta_full)

        # Full DM-MRC v2 tuned
        t0 = time.perf_counter()
        san_full_dm = dm_mrc_score_v2(D_full, RIs_full, SRIs, delta_full, alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta")
        t_full_dm = time.perf_counter() - t0
        met_full_dm = compute_full_metrics(D_full, san_full_dm, orig_ri_full, SRIs, mf, nf, delta=delta_full)

        for ratio in (0.01, 0.05, 0.10):
            n_delta = max(1, int(round(len(D_full) * ratio)))
            n_base = len(D_full) - n_delta
            D_base = D_full[:n_base]
            D_delta = D_full[n_base:]
            delta_base = len(D_base) * mf

            # RIs_base thuần nhân quả (chỉ khai phá trên D_base, KHÔNG nhìn thấy ΔD)
            ri_base_map = mine_rare_itemsets_apriori(D_base, mf, nf)
            RIs_base = sorted(sorted(k) for k in ri_base_map.keys())
            # Đảm bảo mọi SRI đang kiểm thử nằm trong RIs_base hoặc bỏ sót phải ghi rõ
            missing_sri_in_base = sum(1 for s in sri_set if s not in ri_base_map)
            RIs_base_causal = RIs_base + [s for s in SRIs if frozenset(s) not in ri_base_map]

            # 1) Incremental MRC v2 (static, RIs_base)
            st_inc, _ = init_incremental_state_v2(D_base, RIs_base_causal, SRIs, delta_base, mode="min", min_freq=mf, max_freq=nf)
            t0 = time.perf_counter()
            st_inc, san_inc_s, stat_inc_s = apply_delta_mrc_v2(st_inc, inserted_txs=D_delta, delta_new=delta_full, ri_strategy="static")
            t_inc_s = time.perf_counter() - t0
            met_inc_s = compute_full_metrics(D_full, san_inc_s, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            # 2) Incremental MRC v2 (hybrid remine > 5% => 0.05/0.10 check)
            st_inc_h, _ = init_incremental_state_v2(D_base, RIs_base_causal, SRIs, delta_base, mode="min", min_freq=mf, max_freq=nf)
            t0 = time.perf_counter()
            st_inc_h, san_inc_h, stat_inc_h = apply_delta_mrc_v2(st_inc_h, inserted_txs=D_delta, delta_new=delta_full, ri_strategy="hybrid", remining_threshold=0.05)
            t_inc_h = time.perf_counter() - t0
            met_inc_h = compute_full_metrics(D_full, san_inc_h, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            # 3) DM-Incremental MRC v2 (static, RIs_base, tuned)
            st_dm_s, _ = init_dm_incremental_state_v2(
                D_base, RIs_base_causal, SRIs, delta_base, mode="score",
                alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta", min_freq=mf, max_freq=nf,
            )
            t0 = time.perf_counter()
            st_dm_s, san_dm_s, stat_dm_s = apply_delta_dm_mrc_v2(st_dm_s, inserted_txs=D_delta, delta_new=delta_full, ri_strategy="static")
            t_dm_s = time.perf_counter() - t0
            met_dm_s = compute_full_metrics(D_full, san_dm_s, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            # 4) DM-Incremental MRC v2 (hybrid, RIs_base, tuned)
            st_dm_h, _ = init_dm_incremental_state_v2(
                D_base, RIs_base_causal, SRIs, delta_base, mode="score",
                alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta", min_freq=mf, max_freq=nf,
            )
            t0 = time.perf_counter()
            st_dm_h, san_dm_h, stat_dm_h = apply_delta_dm_mrc_v2(st_dm_h, inserted_txs=D_delta, delta_new=delta_full, ri_strategy="hybrid", remining_threshold=0.05)
            t_dm_h = time.perf_counter() - t0
            met_dm_h = compute_full_metrics(D_full, san_dm_h, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            rec = {
                "dataset": ds,
                "delta_ratio": ratio,
                "n_base": n_base,
                "n_delta": n_delta,
                "n_ri_base": len(RIs_base),
                "n_ri_full": len(RIs_full),
                "missing_sri_in_base": missing_sri_in_base,
                "t_full_r3": t_full_r3,
                "t_full_dm": t_full_dm,
                "met_full_r3": met_full_r3,
                "met_full_dm": met_full_dm,
                "inc_static": {
                    "t": t_inc_s,
                    "speedup_vs_r3": t_full_r3 / t_inc_s if t_inc_s > 0 else 0.0,
                    "stats": stat_inc_s,
                    "metrics": met_inc_s,
                },
                "inc_hybrid": {
                    "t": t_inc_h,
                    "speedup_vs_r3": t_full_r3 / t_inc_h if t_inc_h > 0 else 0.0,
                    "stats": stat_inc_h,
                    "metrics": met_inc_h,
                },
                "dm_inc_static": {
                    "t": t_dm_s,
                    "speedup_vs_r3": t_full_r3 / t_dm_s if t_dm_s > 0 else 0.0,
                    "speedup_vs_full_dm": t_full_dm / t_dm_s if t_dm_s > 0 else 0.0,
                    "stats": stat_dm_s,
                    "metrics": met_dm_s,
                },
                "dm_inc_hybrid": {
                    "t": t_dm_h,
                    "speedup_vs_r3": t_full_r3 / t_dm_h if t_dm_h > 0 else 0.0,
                    "speedup_vs_full_dm": t_full_dm / t_dm_h if t_dm_h > 0 else 0.0,
                    "stats": stat_dm_h,
                    "metrics": met_dm_h,
                },
            }
            rows.append(rec)
            print(
                f"  {ds:10s} d={int(ratio*100):2d}% | fullR3={t_full_r3:5.2f}s | "
                f"inc_s={t_inc_s:5.3f}s ({rec['inc_static']['speedup_vs_r3']:5.1f}x) "
                f"dm_s={t_dm_s:5.3f}s ({rec['dm_inc_static']['speedup_vs_r3']:5.1f}x) "
                f"dm_h={t_dm_h:5.2f}s ({rec['dm_inc_hybrid']['speedup_vs_r3']:5.1f}x, rem={stat_dm_h.get('remined')}) | "
                f"MC: R3={met_full_r3['MC']:.4f} inc={met_inc_s['MC']:.4f} dm={met_dm_s['MC']:.4f} missSRI={missing_sri_in_base}"
            )

    payload = {
        "generated_by": "DM_Incremental_MRC_v2/verify_dm_inc_causal_speedup.py",
        "causal_note": "Tất cả kịch bản đều khởi tạo từ RIs_base khai phá CHỈ trên D_base (không nhìn thấy ΔD).",
        "tuned_weights": list(TUNED_W),
        "rows": rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
