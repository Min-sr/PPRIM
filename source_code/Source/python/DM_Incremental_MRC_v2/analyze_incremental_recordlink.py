"""
Cải tiến 4: Phân tích nguyên nhân RecordLink khi ΔD = 10% (Incremental MRC)
làm MC tăng từ 0.4406 lên 0.4895:
  1. Kiểm tra RIs thay đổi thế nào giữa D_base (90%) và D_full (100%)
  2. So sánh ri_strategy='static' vs ri_strategy='remine'
  3. Ghi log số affected_sris, victim_idx, rcount và đối chiếu với full re-run
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from incremental_mrc_v2 import apply_delta_mrc_v2, init_incremental_state_v2
from mrc_core_v2 import (
    FROZEN_DIR,
    compute_full_metrics,
    mine_rare_itemsets_apriori,
    mrc_min_baseline,
    read_itemsets,
)


def analyze_recordlink_delta(ratios=(0.01, 0.05, 0.10)):
    base_dir = os.path.join(FROZEN_DIR, "RecordLink_m0.014_n0.015_sri10")
    D_full = read_itemsets(os.path.join(base_dir, "RecordLink_d.txt"))
    SRIs = read_itemsets(os.path.join(base_dir, "RecordLink_sr_seed0.txt"))
    mf, nf = 0.014, 0.015
    orig_ri_full = mine_rare_itemsets_apriori(D_full, mf, nf)
    RIs_full = [sorted(r) for r in orig_ri_full.keys()]
    delta_full = len(D_full) * mf

    san_full = mrc_min_baseline(D_full, RIs_full, SRIs, delta_full)
    met_full = compute_full_metrics(D_full, san_full, orig_ri_full, SRIs, mf, nf, delta=delta_full)

    report = {
        "dataset": "RecordLink",
        "n_full": len(D_full),
        "n_ri_full": len(RIs_full),
        "delta_full": delta_full,
        "full_rerun_metrics": met_full,
        "ratios": [],
    }

    print("=" * 80)
    print(f"PHÂN TÍCH RECORDLINK INCREMENTAL (full MC={met_full['MC']:.4f}, edits={met_full['edit_count']})")
    print("=" * 80)

    for r in ratios:
        n_delta = max(1, int(round(len(D_full) * r)))
        D_base = D_full[:-n_delta]
        delta_txs = D_full[-n_delta:]
        delta_base = len(D_base) * mf

        orig_ri_base = mine_rare_itemsets_apriori(D_base, mf, nf)
        ri_base_set = set(orig_ri_base.keys())
        ri_full_set = set(orig_ri_full.keys())
        added_ris = ri_full_set - ri_base_set
        removed_ris = ri_base_set - ri_full_set
        RIs_union = [sorted(x) for x in (ri_base_set | ri_full_set)]

        ratio_info = {
            "ratio": r,
            "n_base": len(D_base),
            "n_delta": n_delta,
            "ri_base_count": len(ri_base_set),
            "ri_full_count": len(ri_full_set),
            "ri_added_in_full": len(added_ris),
            "ri_removed_in_full": len(removed_ris),
            "strategies": {},
        }
        print(
            f"\n[ΔD = {int(r*100)}% ({n_delta} tx)] |RI_base|={len(ri_base_set)}, |RI_full|={len(ri_full_set)}, "
            f"+{len(added_ris)} / -{len(removed_ris)} RIs thay đổi"
        )

        for strat in ("static", "remine"):
            # Dùng RIs_base cho trường hợp phản ánh đúng thực tế (D_base chỉ biết RIs_base)
            st, _ = init_incremental_state_v2(
                D_base, [sorted(x) for x in ri_base_set], SRIs, delta_base,
                mode="min", min_freq=mf, max_freq=nf, strict_validation=False,
            )
            pre_sri_sups = {
                tuple(s): st.supports[tuple(s)] for s in SRIs
            }
            t0 = time.perf_counter()
            st, san_inc, stats = apply_delta_mrc_v2(
                st, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy=strat, capture_trace=True
            )
            dt = time.perf_counter() - t0
            met_inc = compute_full_metrics(D_full, san_inc, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            # Kiểm tra bao nhiêu giao dịch victim được chọn từ phần cũ D_base vs phần mới delta_txs
            trace = stats.pop("trace_log", [])
            victims_in_base = sum(1 for item in trace if item["victim_idx"] < len(D_base))
            victims_in_delta = len(trace) - victims_in_base

            # Kiểm tra bao nhiêu giao dịch bị sửa ở D_base so với san_full
            diff_in_base = sum(
                1 for idx in range(len(D_base)) if set(san_inc[idx]) != set(san_full[idx])
            )

            strat_rec = {
                "runtime": dt,
                "metrics": met_inc,
                "remined": stats["remined"],
                "affected_sris": stats["affected_sris"],
                "affected_sri_list": stats["affected_sri_list"],
                "delta_edits": stats["edits"],
                "victims_in_base": victims_in_base,
                "victims_in_delta": victims_in_delta,
                "tx_diff_vs_full_in_D_base": diff_in_base,
                "sample_trace_first5": trace[:5],
            }
            ratio_info["strategies"][strat] = strat_rec
            print(
                f"  strategy={strat:6s} | remined={str(stats['remined']):5s} | "
                f"affected_sris={stats['affected_sris']:2d} | delta_edits={stats['edits']:3d} "
                f"(in D_base={victims_in_base}, in ΔD={victims_in_delta}) | "
                f"diff_tx_in_D_base={diff_in_base:4d} | "
                f"MC={met_inc['MC']:.4f} AC={met_inc['AC']:.4f} ISS={met_inc['ISS']:.4f} edits_total={met_inc['edit_count']} t={dt:.2f}s"
            )

        report["ratios"].append(ratio_info)

    source_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    out_dir = os.path.join(source_root, "results", "python_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "recordlink_incremental_analysis.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved RecordLink analysis to: {out_path}")
    return report


if __name__ == "__main__":
    analyze_recordlink_delta()
