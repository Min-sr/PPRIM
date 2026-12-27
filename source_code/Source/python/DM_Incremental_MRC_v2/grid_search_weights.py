"""
Cải tiến 2: Grid search trọng số (alpha, beta, gamma, lam) cho DM-MRC v2
4 x 3 x 3 x 3 = 108 tổ hợp trên RecordLink (và Chainstore với SRI >= 2).
Chọn tổ hợp tốt nhất theo tiêu chí: HF == 0, MC <= V0 và edit_count < V0,
đồng thời trích xuất Pareto frontier của trade-off (MC, edit_count).
"""

from collections import defaultdict
import itertools
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dm_mrc_v2 import clone_dm_precomputed_v2, prepare_dm_mrc_v2, run_dm_mrc_from_prepared_v2
from mrc_core_v2 import (
    FROZEN_DIR,
    compute_full_metrics,
    compute_supports,
    evaluate_sanitization,
    mine_rare_itemsets_apriori,
    mrc_min_baseline,
    read_itemsets,
)

GRID = {
    "alpha": [0.5, 1.0, 2.0, 4.0],
    "beta": [0.0, 0.5, 1.0],
    "gamma": [0.0, 0.5, 1.0],
    "lam": [0.5, 1.0, 2.0],
}


def _build_orig_tids(database):
    tids = defaultdict(set)
    for idx, trans in enumerate(database):
        for it in trans:
            tids[it].add(idx)
    return tids


def _mine_ri_from_updated_tids(orig_db, orig_tids, san_db, min_freq, max_freq):
    """Khai phá chính xác RI(D') bằng cách cập nhật chỉ các giao dịch bị sửa trên orig_tids."""
    n_tx = len(orig_db)
    min_sup = math.ceil(min_freq * n_tx - 1e-12)
    max_sup_exclusive = max_freq * n_tx

    removed_by_item = defaultdict(set)
    for idx, (t_o, t_s) in enumerate(zip(orig_db, san_db)):
        if t_o is not t_s and len(t_o) != len(t_s):
            for it in set(t_o) - set(t_s):
                removed_by_item[it].add(idx)

    san_tids = {}
    for it, tids in orig_tids.items():
        if it in removed_by_item:
            san_tids[it] = tids - removed_by_item[it]
        else:
            san_tids[it] = tids

    freq_items = sorted(
        [(it, tids) for it, tids in san_tids.items() if len(tids) >= min_sup],
        key=lambda x: (len(x[1]), x[0]),
    )
    rare = {}

    def _eclat(prefix, candidates):
        for i, (it, tids) in enumerate(candidates):
            new_prefix = prefix | {it}
            sup = len(tids)
            if sup < max_sup_exclusive:
                rare[new_prefix] = sup
            next_cands = []
            for j in range(i + 1, len(candidates)):
                it2, tids2 = candidates[j]
                inter = tids & tids2
                if len(inter) >= min_sup:
                    next_cands.append((it2, inter))
            if next_cands:
                _eclat(new_prefix, next_cands)

    _eclat(frozenset(), freq_items)
    return rare


def compute_fast_metrics(orig_db, orig_tids, san_db, orig_ri_sups, sri_list, min_freq, max_freq, delta):
    san_ri_sups = _mine_ri_from_updated_tids(orig_db, orig_tids, san_db, min_freq, max_freq)
    met = evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sri_list)

    sri_set = {frozenset(s) for s in sri_list}
    orig_ri = set(orig_ri_sups.keys())
    san_ri = set(san_ri_sups.keys())
    nsri = orig_ri - sri_set
    nsri_prime = san_ri - sri_set

    edit_count = 0
    modified_tx = 0
    for t_o, t_s in zip(orig_db, san_db):
        if t_o is not t_s and len(t_o) != len(t_s):
            edit_count += len(t_o) - len(t_s)
            modified_tx += 1

    met["edit_count"] = edit_count
    met["modified_tx"] = modified_tx
    met["modified_tx_pct"] = (modified_tx / len(orig_db) * 100.0) if orig_db else 0.0
    met["lost_nsri"] = len(nsri - nsri_prime)
    met["artificial_ri"] = len(nsri_prime - nsri)
    met["unhidden_sri"] = len(sri_set & san_ri)
    post_sups = compute_supports(sri_list, san_db)
    met["max_sri_sup_after"] = max(post_sups.values(), default=0)
    met["all_below_delta"] = all(v < delta for v in post_sups.values())
    return met


def _pareto_tradeoff(records):
    """Pareto frontier tối thiểu hóa đồng thời MC và edit_count (với HF == 0)."""
    frontier = []
    for r in records:
        if r["HF"] != 0.0:
            continue
        dominated = False
        for o in records:
            if o["HF"] != 0.0:
                continue
            if (
                o["MC"] <= r["MC"]
                and o["edit_count"] <= r["edit_count"]
                and (o["MC"] < r["MC"] or o["edit_count"] < r["edit_count"])
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(r)
    frontier.sort(key=lambda x: (x["MC"], x["edit_count"]))
    return frontier


def run_grid_on_dataset(
    name,
    d_path,
    r_path,
    sr_path,
    min_freq,
    max_freq,
    f_border_mode="near_delta",
    out_dir=None,
):
    D = read_itemsets(d_path)
    RIs = read_itemsets(r_path)
    SRIs = read_itemsets(sr_path)
    delta = len(D) * min_freq
    orig_ri = mine_rare_itemsets_apriori(D, min_freq, max_freq)

    # V0 Baseline
    t0 = time.perf_counter()
    san_v0 = mrc_min_baseline(D, RIs, SRIs, delta)
    t_v0 = time.perf_counter() - t0
    met_v0 = compute_full_metrics(D, san_v0, orig_ri, SRIs, min_freq, max_freq, delta=delta)

    # Tiền xử lý DM-MRC v2 1 lần duy nhất rồi clone cho 108 tổ hợp
    sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state = prepare_dm_mrc_v2(
        D, RIs, SRIs, delta, f_border_mode=f_border_mode
    )
    orig_tids = _build_orig_tids(sanitized_db)

    combos = list(itertools.product(GRID["alpha"], GRID["beta"], GRID["gamma"], GRID["lam"]))
    print(f"=== GRID SEARCH ({name}, mode={f_border_mode}, {len(combos)} tổ hợp) ===")
    print(
        f"  V0 baseline: HF={met_v0['HF']:.4f}, MC={met_v0['MC']:.4f}, AC={met_v0['AC']:.4f}, "
        f"ISS={met_v0['ISS']:.4f}, DSS={met_v0['DSS']:.4f}, edits={met_v0['edit_count']}, t={t_v0:.2f}s"
    )

    results = []
    seen_outputs = {}
    for idx, (a, b, g, l) in enumerate(combos, 1):
        bundle = clone_dm_precomputed_v2(
            sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state
        )
        t0 = time.perf_counter()
        san = run_dm_mrc_from_prepared_v2(bundle, delta=delta, mode="score", alpha=a, beta=b, gamma=g, lam=l)
        dt = time.perf_counter() - t0

        # Chỉ băm những giao dịch bị sửa để kiểm tra trùng output siêu nhanh
        changed_sig = tuple((i, tuple(san[i])) for i in range(len(san)) if san[i] is not sanitized_db[i])
        if changed_sig in seen_outputs:
            met = dict(seen_outputs[changed_sig])
        else:
            met = compute_fast_metrics(sanitized_db, orig_tids, san, orig_ri, SRIs, min_freq, max_freq, delta)
            seen_outputs[changed_sig] = dict(met)

        rec = {
            "alpha": a,
            "beta": b,
            "gamma": g,
            "lam": l,
            "runtime": dt,
            **met,
        }
        results.append(rec)
        if idx % 27 == 0:
            print(f"  ... đã chạy {idx}/{len(combos)} tổ hợp (unique={len(seen_outputs)})", flush=True)

    strictly_better = [
        r for r in results if r["HF"] == 0.0 and r["MC"] <= met_v0["MC"] and r["edit_count"] < met_v0["edit_count"]
    ]
    mc_better = [r for r in results if r["HF"] == 0.0 and r["MC"] < met_v0["MC"]]
    pareto = _pareto_tradeoff(results)

    ranked = sorted(results, key=lambda r: (r["MC"], r["edit_count"], -r["ISS"]))
    print(f"  Unique sanitized DBs: {len(seen_outputs)}/{len(combos)}")
    print(f"  MC <= V0 & edits < V0: {len(strictly_better)} | MC < V0: {len(mc_better)}")
    print("  Top 5 configs:")
    for r in ranked[:5]:
        print(
            f"    (a={r['alpha']}, b={r['beta']}, g={r['gamma']}, l={r['lam']}) | "
            f"MC={r['MC']:.4f} AC={r['AC']:.4f} ISS={r['ISS']:.4f} edits={r['edit_count']} t={r['runtime']:.2f}s"
        )
    print("  Pareto frontier (MC vs edit_count):")
    for r in pareto[:10]:
        print(
            f"    MC={r['MC']:.4f}, edits={r['edit_count']} "
            f"(a={r['alpha']}, b={r['beta']}, g={r['gamma']}, l={r['lam']})"
        )

    payload = {
        "dataset": name,
        "f_border_mode": f_border_mode,
        "v0_baseline": met_v0,
        "total_combos": len(combos),
        "unique_outputs": len(seen_outputs),
        "count_mc_le_v0_and_edits_lt_v0": len(strictly_better),
        "count_mc_lt_v0": len(mc_better),
        "top5": ranked[:5],
        "pareto_frontier": pareto,
        "all_results": results,
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"grid_search_{name}_{f_border_mode}.json")
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, ensure_ascii=False)
        print(f"  Saved grid search to: {out_path}\n")

    return payload


if __name__ == "__main__":
    source_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    out_dir = os.path.join(source_root, "results", "python_v2")
    rl_dir = os.path.join(FROZEN_DIR, "RecordLink_m0.014_n0.015_sri10")
    run_grid_on_dataset(
        "RecordLink",
        os.path.join(rl_dir, "RecordLink_d.txt"),
        os.path.join(rl_dir, "RecordLink_r.txt"),
        os.path.join(rl_dir, "RecordLink_sr_seed0.txt"),
        0.014,
        0.015,
        f_border_mode="rare_active",
        out_dir=out_dir,
    )
    run_grid_on_dataset(
        "RecordLink",
        os.path.join(rl_dir, "RecordLink_d.txt"),
        os.path.join(rl_dir, "RecordLink_r.txt"),
        os.path.join(rl_dir, "RecordLink_sr_seed0.txt"),
        0.014,
        0.015,
        f_border_mode="near_delta",
        out_dir=out_dir,
    )
