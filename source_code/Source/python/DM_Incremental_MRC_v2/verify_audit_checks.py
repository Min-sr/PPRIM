"""
Kiểm chứng toàn diện các điểm nghi vấn (Mục 4.1 & 4.2):
  1. Đối chiếu khớp số liệu giữa full_3way_6datasets.json và dm_incremental_results.json.
  2. Kiểm chứng out-of-sample trọng số tuned (0.5, 0.5, 0.5, 1.0) trên RecordLink seed1..4, k25, len2 & Mushrooms seed1..2.
  3. Tách riêng tốc độ của lazy min-heap + COW (v2 MRC-MIN thuần) vs 523_optimized MRC-MIN trên 6 bộ.
  4. Kiểm tra F_border trong select_pareto_v2 trên RecordLink (tần suất strict Pareto vs fallback tie-break Icount).
  5. & 10. Chạy đối chiếu incremental_mrc_v2 (static vs remine) trên cả 6 bộ với ΔD ∈ {1%, 5%, 10%}.
  6. Ablation tách nguyên nhân MC giảm ở DM-Incremental v2 trên RecordLink (Base vs Delta).
  9. Giải thích tại sao V0 và v2 trùng nhau trên Foodmart_ge2 & Chainstore_ge2.
"""

from collections import defaultdict
import heapq
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dm_incremental_mrc_v2 import apply_delta_dm_mrc_v2, init_dm_incremental_state_v2
from dm_mrc_v2 import (
    dm_mrc_pareto_v2,
    dm_mrc_score_v2,
    dm_mrc_v2,
    pareto_frontier_v2,
    prepare_dm_mrc_v2,
    select_pareto_v2,
    select_score_v2,
)
from incremental_mrc_v2 import apply_delta_mrc_v2, init_incremental_state_v2
from mrc_core_v2 import (
    BASE_DIR,
    FROZEN_DIR,
    build_index_table,
    calculate_Icount_MRC_MIN,
    compute_Rcount_single,
    compute_full_metrics,
    mine_rare_itemsets_apriori,
    mrc_min_baseline,
    precompute_rare_counts,
    read_itemsets,
    select_victim_transaction,
    validate_inputs,
)

RESULTS_DIR = os.path.join(BASE_DIR, "results", "python_v2")
VARIANTS_DIR = os.path.join(FROZEN_DIR, "sri_variants")

DATASET_CONFIGS = [
    ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_d.txt",   "Foodmart_r.txt",   "Foodmart_sr_seed0.txt",   0.003, 0.006),
    ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_d.txt",  "Mushrooms_r.txt",  "Mushrooms_sr_seed0.txt",  0.45,  0.65),
    ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_d.txt",     "Retail_r.txt",     "Retail_sr_seed0.txt",     0.005, 0.01),
    ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01,  0.02),
    ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
    ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012),
]

TUNED_W = (0.5, 0.5, 0.5, 1.0)


def check1_json_consistency():
    print("\n" + "=" * 80)
    print("CHECK 1: ĐỐI CHIẾU full_3way_6datasets.json vs dm_incremental_results.json")
    print("=" * 80)
    p3 = json.load(open(os.path.join(FROZEN_DIR, "full_3way_6datasets.json"), encoding="utf-8"))
    pv1 = json.load(open(os.path.join(BASE_DIR, "results", "python_v1", "dm_incremental_results.json"), encoding="utf-8"))

    by_3 = {r["dataset"]: r["523_optimized"] for r in p3["datasets"] if r["algo"] == "MRC-MIN"}
    by_v1 = {r["dataset"]: r for r in pv1["dm_mrc"] if r["variant"] == "V0_MRC_orig"}

    metric_keys = ["HF", "MC", "AC", "ISS", "DSS", "edit_count", "modified_tx", "lost_nsri", "artificial_ri"]
    report = []
    for ds, _, _, _, _, _, _ in DATASET_CONFIGS:
        m3 = by_3[ds]
        m1 = by_v1[ds]
        diffs = {k: abs(m3[k] - m1[k]) for k in metric_keys}
        max_diff = max(diffs.values())
        assert max_diff < 1e-12, f"Lệch metric ở {ds}: {diffs}"
        row = {
            "dataset": ds,
            "max_metric_diff": max_diff,
            "runtime_3way_s": round(m3["runtime"], 4),
            "runtime_v1_V0_s": round(m1["runtime"], 4),
        }
        report.append(row)
        print(
            f"  {ds:10s} | max_metric_diff={max_diff:.1e} | "
            f"runtime_3way={m3['runtime']:.2f}s vs runtime_v1_V0={m1['runtime']:.2f}s (cùng chất lượng 100%)"
        )
    return report


def mrc_min_lazy_heap(database, rare_itemsets, sensitive_rare_itemsets, delta):
    """
    MRC-MIN chuẩn (y hệt thuật toán 523_optimized), CHỈ bổ sung lazy min-heap
    để tách riêng speedup của lazy heap khỏi thay đổi thuật toán DM-MRC.
    """
    sanitized_db, unique_ris, unique_sris, _ = validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=True
    )
    rare_sets = [frozenset(r) for r in unique_ris]
    icount = calculate_Icount_MRC_MIN(unique_ris)
    rare_counts = precompute_rare_counts(sanitized_db, rare_sets)
    index_table = {k: set(v) for k, v in build_index_table(sanitized_db, unique_sris).items()}
    supports = {k: len(v) for k, v in index_table.items()}

    item_to_sris = defaultdict(list)
    sri_heaps = {}
    for sri in unique_sris:
        sk = tuple(sri)
        for it in sk:
            item_to_sris[it].append(sk)
        h = [(rare_counts[idx], idx) for idx in index_table.get(sk, ())]
        heapq.heapify(h)
        sri_heaps[sk] = h

    for sri in unique_sris:
        sk = tuple(sri)
        heap = sri_heaps[sk]
        while supports[sk] >= delta:
            candidates = index_table.get(sk)
            if not candidates:
                break
            victim_idx = None
            while heap:
                rc_val, cand_idx = heapq.heappop(heap)
                if cand_idx in candidates and rc_val == rare_counts[cand_idx]:
                    victim_idx = cand_idx
                    break
            if victim_idx is None:
                victim_idx = select_victim_transaction(candidates, rare_counts)

            victim_trans = sanitized_db[victim_idx]
            item_vic = min(sri, key=lambda it: (icount.get(it, 0), it))
            if item_vic not in victim_trans:
                candidates.remove(victim_idx)
                supports[sk] = len(candidates)
                continue

            victim_trans.remove(item_vic)
            new_rc = compute_Rcount_single(victim_trans, rare_sets)
            rare_counts[victim_idx] = new_rc

            for other_sk in item_to_sris.get(item_vic, ()):
                idx_set = index_table[other_sk]
                if victim_idx in idx_set:
                    idx_set.remove(victim_idx)
                    supports[other_sk] -= 1

            for other_sk, idx_set in index_table.items():
                if victim_idx in idx_set:
                    heapq.heappush(sri_heaps[other_sk], (new_rc, victim_idx))

    return sanitized_db


def check3_lazy_heap_isolation():
    print("\n" + "=" * 80)
    print("CHECK 3: TÁCH ĐÓNG GÓP LAZY MIN-HEAP (523_opt MRC-MIN vs v2 MRC-MIN_lazy_heap)")
    print("=" * 80)
    rows = []
    for name, folder, df, rf, srf, mf, nf in DATASET_CONFIGS:
        base = os.path.join(FROZEN_DIR, folder)
        D = read_itemsets(os.path.join(base, df))
        RIs = read_itemsets(os.path.join(base, rf))
        SRIs = read_itemsets(os.path.join(base, srf))
        delta = len(D) * mf

        t0 = time.perf_counter()
        san_opt = mrc_min_baseline(D, RIs, SRIs, delta)
        t_opt = time.perf_counter() - t0

        t0 = time.perf_counter()
        san_heap = mrc_min_lazy_heap(D, RIs, SRIs, delta)
        t_heap = time.perf_counter() - t0

        assert san_opt == san_heap, f"Lazy heap không bảo toàn output trên {name}!"
        speedup = t_opt / t_heap if t_heap > 0 else 0.0
        rows.append({
            "dataset": name,
            "t_523_opt": t_opt,
            "t_lazy_heap_mrc_min": t_heap,
            "speedup_lazy_heap_vs_523opt": speedup,
            "exact_same_db": True,
        })
        print(f"  {name:10s} | 523_opt={t_opt:6.2f}s | MRC-MIN+lazy_heap={t_heap:6.2f}s | speedup={speedup:.2f}x | exact_same=True")
    return rows


def check4_pareto_fborder_audit():
    print("\n" + "=" * 80)
    print("CHECK 4: KIỂM TRA select_pareto_v2 & F_border TRÊN RecordLink")
    print("=" * 80)
    base = os.path.join(FROZEN_DIR, "RecordLink_m0.014_n0.015_sri10")
    D = read_itemsets(os.path.join(base, "RecordLink_d.txt"))
    RIs = read_itemsets(os.path.join(base, "RecordLink_r.txt"))
    SRIs = read_itemsets(os.path.join(base, "RecordLink_sr_seed0.txt"))
    delta = len(D) * 0.014
    orig_ri = mine_rare_itemsets_apriori(D, 0.014, 0.015)

    out = {}
    for fb_mode in ("rare_active", "near_delta"):
        sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount, state = prepare_dm_mrc_v2(
            D, RIs, SRIs, delta, f_border_mode=fb_mode
        )
        # Đo trực tiếp tần suất frontier_len == 1 vs fallback tie-break trên các bước đa ứng viên
        multi_cand_steps = 0
        strict_pareto_wins = 0
        tiebreak_fallbacks = 0

        # Chạy nhanh với hook nhẹ qua wrapper cục bộ trên select_pareto_v2
        import dm_mrc_v2 as _dm
        orig_sel = _dm.select_pareto_v2

        def tracked_select_pareto(candidates, S, N, F_border, E, icount):
            nonlocal multi_cand_steps, strict_pareto_wins, tiebreak_fallbacks
            if len(candidates) > 1:
                multi_cand_steps += 1
                fr = pareto_frontier_v2(candidates, S, N, F_border, E)
                if len(fr) == 1:
                    strict_pareto_wins += 1
                else:
                    tiebreak_fallbacks += 1
            return orig_sel(candidates, S, N, F_border, E, icount)

        _dm.select_pareto_v2 = tracked_select_pareto
        try:
            san = _dm.run_dm_mrc_from_prepared_v2(
                {
                    "db": sanitized_db,
                    "ris": unique_ris,
                    "sris": unique_sris,
                    "nsris": unique_nsris,
                    "rare_counts": rare_counts,
                    "icount": icount,
                    "state": state,
                },
                delta=delta,
                mode="pareto",
                dynamic=True,
            )
        finally:
            _dm.select_pareto_v2 = orig_sel

        met = compute_full_metrics(D, san, orig_ri, SRIs, 0.014, 0.015, delta=delta)
        out[fb_mode] = {
            "multi_cand_steps": multi_cand_steps,
            "strict_pareto_wins": strict_pareto_wins,
            "tiebreak_fallbacks": tiebreak_fallbacks,
            "metrics": met,
        }
        print(
            f"  mode={fb_mode:11s} | multi_cand={multi_cand_steps} | strict_Pareto_len1={strict_pareto_wins} | "
            f"fallback_icount={tiebreak_fallbacks} | MC={met['MC']:.4f} AC={met['AC']:.4f} edits={met['edit_count']}"
        )
    return out


def check2_7_out_of_sample_weights():
    print("\n" + "=" * 80)
    print("CHECK 2 & 7: KIỂM CHỨNG OUT-OF-SAMPLE TRỌNG SỐ TUNED (0.5, 0.5, 0.5, 1.0)")
    print("=" * 80)
    cases = []
    rl_base = os.path.join(FROZEN_DIR, "RecordLink_m0.014_n0.015_sri10")
    rl_d = read_itemsets(os.path.join(rl_base, "RecordLink_d.txt"))
    rl_r = read_itemsets(os.path.join(rl_base, "RecordLink_r.txt"))
    rl_orig_ri = mine_rare_itemsets_apriori(rl_d, 0.014, 0.015)

    for label, srf in [
        ("RL_k10_seed0", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k10_seed0.txt")),
        ("RL_k10_seed1", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k10_seed1.txt")),
        ("RL_k10_seed2", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k10_seed2.txt")),
        ("RL_k10_seed3", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k10_seed3.txt")),
        ("RL_k10_seed4", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k10_seed4.txt")),
        ("RL_k25_seed0", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_k25_seed0.txt")),
        ("RL_lenge2_k10_seed0", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_lenge2_k10_seed0.txt")),
        ("RL_len3_k10_seed0", os.path.join(VARIANTS_DIR, "RecordLink", "RecordLink_len3_k10_seed0.txt")),
    ]:
        cases.append((label, rl_d, rl_r, read_itemsets(srf), rl_orig_ri, 0.014, 0.015))

    mush_base = os.path.join(FROZEN_DIR, "Mushrooms_m0.45_n0.65_sri10")
    mush_d = read_itemsets(os.path.join(mush_base, "Mushrooms_d.txt"))
    mush_r = read_itemsets(os.path.join(mush_base, "Mushrooms_r.txt"))
    mush_orig_ri = mine_rare_itemsets_apriori(mush_d, 0.45, 0.65)
    for label, srf in [
        ("Mush_k10_seed1", os.path.join(VARIANTS_DIR, "Mushrooms", "Mushrooms_k10_seed1.txt")),
        ("Mush_k10_seed2", os.path.join(VARIANTS_DIR, "Mushrooms", "Mushrooms_k10_seed2.txt")),
        ("Mush_len2_k10_seed0", os.path.join(VARIANTS_DIR, "Mushrooms", "Mushrooms_len2_k10_seed0.txt")),
    ]:
        cases.append((label, mush_d, mush_r, read_itemsets(srf), mush_orig_ri, 0.45, 0.65))

    a, b, g, l = TUNED_W
    rows = []
    for label, D, RIs, SRIs, orig_ri, mf, nf in cases:
        delta = len(D) * mf
        san_v0 = mrc_min_lazy_heap(D, RIs, SRIs, delta)
        met_v0 = compute_full_metrics(D, san_v0, orig_ri, SRIs, mf, nf, delta=delta)

        san_def = dm_mrc_score_v2(D, RIs, SRIs, delta, f_border_mode="near_delta")
        met_def = compute_full_metrics(D, san_def, orig_ri, SRIs, mf, nf, delta=delta)

        san_tuned = dm_mrc_score_v2(D, RIs, SRIs, delta, alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta")
        met_tuned = compute_full_metrics(D, san_tuned, orig_ri, SRIs, mf, nf, delta=delta)

        rows.append({"case": label, "V0": met_v0, "v2_default": met_def, "v2_tuned": met_tuned})
        print(
            f"  {label:20s} | V0: MC={met_v0['MC']:.4f} AC={met_v0['AC']:.4f} ISS={met_v0['ISS']:.4f} ed={met_v0['edit_count']:4d} | "
            f"def: MC={met_def['MC']:.4f} | "
            f"tuned: MC={met_tuned['MC']:.4f} AC={met_tuned['AC']:.4f} ISS={met_tuned['ISS']:.4f} ed={met_tuned['edit_count']:4d}"
        )
    return rows


def check5_10_static_vs_remine_all6():
    print("\n" + "=" * 80)
    print("CHECK 5 & 10: ĐỐI CHIẾU incremental_mrc_v2 static vs remine TRÊN 6 BỘ")
    print("=" * 80)
    rows = []
    for name, folder, df, rf, srf, mf, nf in DATASET_CONFIGS:
        base = os.path.join(FROZEN_DIR, folder)
        D_full = read_itemsets(os.path.join(base, df))
        SRIs = read_itemsets(os.path.join(base, srf))
        orig_ri_full = mine_rare_itemsets_apriori(D_full, mf, nf)

        for r in (0.01, 0.05, 0.10):
            n_delta = max(1, int(round(len(D_full) * r)))
            D_base = D_full[:-n_delta]
            delta_txs = D_full[-n_delta:]
            delta_base = len(D_base) * mf
            delta_full = len(D_full) * mf

            orig_ri_base = mine_rare_itemsets_apriori(D_base, mf, nf)
            RIs_base = [sorted(x) for x in orig_ri_base.keys()]

            st_stat, _ = init_incremental_state_v2(
                D_base, RIs_base, SRIs, delta_base, mode="min", min_freq=mf, max_freq=nf, strict_validation=False
            )
            t0 = time.perf_counter()
            st_stat, san_stat, _ = apply_delta_mrc_v2(
                st_stat, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="static"
            )
            t_stat = time.perf_counter() - t0
            met_stat = compute_full_metrics(D_full, san_stat, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            st_rem, _ = init_incremental_state_v2(
                D_base, RIs_base, SRIs, delta_base, mode="min", min_freq=mf, max_freq=nf, strict_validation=False
            )
            t0 = time.perf_counter()
            st_rem, san_rem, _ = apply_delta_mrc_v2(
                st_rem, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="remine"
            )
            t_rem = time.perf_counter() - t0
            met_rem = compute_full_metrics(D_full, san_rem, orig_ri_full, SRIs, mf, nf, delta=delta_full)

            exact_same_db = (san_stat == san_rem)
            mc_diff = abs(met_stat["MC"] - met_rem["MC"])
            edit_diff = abs(met_stat["edit_count"] - met_rem["edit_count"])
            rows.append({
                "dataset": name,
                "ratio": r,
                "t_static": t_stat,
                "t_remine": t_rem,
                "exact_same_db": exact_same_db,
                "mc_diff": mc_diff,
                "edit_diff": edit_diff,
                "met_static": met_stat,
                "met_remine": met_rem,
            })
            print(
                f"  {name:10s} Δ={int(r*100):2d}% | t_stat={t_stat:5.2f}s t_rem={t_rem:5.2f}s | "
                f"same_db={exact_same_db} mc_diff={mc_diff:.4f} ed_diff={edit_diff} | "
                f"MC={met_stat['MC']:.4f}/{met_rem['MC']:.4f} ed={met_stat['edit_count']}/{met_rem['edit_count']}"
            )
    return rows


def check6_dm_incremental_ablation():
    print("\n" + "=" * 80)
    print("CHECK 6: ABLATION DM-INCREMENTAL v2 TRÊN RecordLink (Base vs Delta)")
    print("=" * 80)
    base = os.path.join(FROZEN_DIR, "RecordLink_m0.014_n0.015_sri10")
    D_full = read_itemsets(os.path.join(base, "RecordLink_d.txt"))
    SRIs = read_itemsets(os.path.join(base, "RecordLink_sr_seed0.txt"))
    mf, nf = 0.014, 0.015
    orig_ri_full = mine_rare_itemsets_apriori(D_full, mf, nf)
    RIs_full = [sorted(r) for r in orig_ri_full.keys()]
    delta_full = len(D_full) * mf

    san_full_v0 = mrc_min_lazy_heap(D_full, RIs_full, SRIs, delta_full)
    met_full_v0 = compute_full_metrics(D_full, san_full_v0, orig_ri_full, SRIs, mf, nf, delta=delta_full)
    a, b, g, l = TUNED_W
    san_full_dm = dm_mrc_score_v2(D_full, RIs_full, SRIs, delta_full, alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta")
    met_full_dm = compute_full_metrics(D_full, san_full_dm, orig_ri_full, SRIs, mf, nf, delta=delta_full)

    rows = []
    for r in (0.01, 0.05, 0.10):
        n_delta = max(1, int(round(len(D_full) * r)))
        D_base = D_full[:-n_delta]
        delta_txs = D_full[-n_delta:]
        delta_base = len(D_base) * mf
        orig_ri_base = mine_rare_itemsets_apriori(D_base, mf, nf)
        RIs_base = [sorted(x) for x in orig_ri_base.keys()]

        # A: Base=MRC-MIN + Delta=MRC-MIN
        st_a, _ = init_incremental_state_v2(D_base, RIs_base, SRIs, delta_base, mode="min", strict_validation=False)
        _, san_a, _ = apply_delta_mrc_v2(st_a, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="static")
        met_a = compute_full_metrics(D_full, san_a, orig_ri_full, SRIs, mf, nf, delta=delta_full)

        # B: Base=DM-MRC(tuned) + Delta=MRC-MIN (khởi tạo D_base bằng DM, rồi chạy Delta bằng Icount gốc)
        st_dm_init, san_dm_base = init_dm_incremental_state_v2(
            D_base, RIs_base, SRIs, delta_base, mode="score", alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta", strict_validation=False
        )
        # Bơm bản sanitized D_base của DM-MRC vào IncrementalMRCStateV2 để chỉ cập nhật ΔD bằng MRC-MIN thuần
        st_b, _ = init_incremental_state_v2(D_base, RIs_base, SRIs, delta_base, mode="min", strict_validation=False)
        st_b.sanitized_db = [t.copy() for t in st_dm_init.sanitized_db]
        from incremental_mrc_v2 import _build_sri_tid_sets_v2
        st_b.rare_counts = precompute_rare_counts(st_b.sanitized_db, st_b.rare_sets)
        st_b.tid_set, st_b.supports = _build_sri_tid_sets_v2(st_b.sanitized_db, st_b.sris)
        _, san_b, _ = apply_delta_mrc_v2(st_b, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="static")
        met_b = compute_full_metrics(D_full, san_b, orig_ri_full, SRIs, mf, nf, delta=delta_full)

        # C: Base=DM-MRC(tuned) + Delta=DM-MRC(tuned) (DM-Incremental v2 đầy đủ)
        st_c, _ = init_dm_incremental_state_v2(
            D_base, RIs_base, SRIs, delta_base, mode="score", alpha=a, beta=b, gamma=g, lam=l, f_border_mode="near_delta", strict_validation=False
        )
        _, san_c, _ = apply_delta_dm_mrc_v2(st_c, inserted_txs=delta_txs, delta_new=delta_full, ri_strategy="static")
        met_c = compute_full_metrics(D_full, san_c, orig_ri_full, SRIs, mf, nf, delta=delta_full)

        rows.append({"ratio": r, "Inc_MRC": met_a, "DM_base_Inc_delta": met_b, "DM_Incremental": met_c})
        print(
            f"  ΔD={int(r*100):2d}% | Inc(MIN+MIN): MC={met_a['MC']:.4f} AC={met_a['AC']:.4f} ed={met_a['edit_count']} | "
            f"DM_base+MIN_delta: MC={met_b['MC']:.4f} AC={met_b['AC']:.4f} ed={met_b['edit_count']} | "
            f"DM_Inc(DM+DM): MC={met_c['MC']:.4f} AC={met_c['AC']:.4f} ed={met_c['edit_count']}"
        )
    return {"full_v0": met_full_v0, "full_dm_tuned": met_full_dm, "ratios": rows}


def check9_ge2_monotonic_check():
    print("\n" + "=" * 80)
    print("CHECK 9: GIẢI THÍCH ĐỒNG THUẬN TRÊN Foodmart_ge2 & Chainstore_ge2")
    print("=" * 80)
    a, b, g, l = TUNED_W
    rows = []
    for name, mf, sr_file in [
        ("Foodmart_ge2", 0.0005, "Foodmart_ge2_lenge2_k10_seed0.txt"),
        ("Chainstore_ge2", 0.001, "Chainstore_ge2_lenge2_k10_seed0.txt"),
    ]:
        ds_dir = os.path.join(VARIANTS_DIR, name)
        D = read_itemsets(os.path.join(ds_dir, f"{name}_d.txt"))
        RIs = read_itemsets(os.path.join(ds_dir, f"{name}_r.txt"))
        SRIs = read_itemsets(os.path.join(ds_dir, sr_file))
        delta = len(D) * mf

        pre = prepare_dm_mrc_v2(D, RIs, SRIs, delta, f_border_mode="near_delta")
        sanitized_db, unique_ris, unique_sris, unique_nsris, rare_counts, icount_dyn, state = pre
        icount_orig = calculate_Icount_MRC_MIN(unique_ris)

        import dm_mrc_v2 as _dm
        orig_sel = _dm.select_score_v2
        total_decisions = 0
        same_as_v0_icount = 0
        diff_from_v0 = 0

        def audit_score(candidates, S, N, F_border, E, alpha=1.0, beta=1.0, gamma=1.0, lam=1.0, icount=None):
            nonlocal total_decisions, same_as_v0_icount, diff_from_v0
            chosen_dm = orig_sel(candidates, S, N, F_border, E, alpha=alpha, beta=beta, gamma=gamma, lam=lam, icount=icount)
            if len(candidates) > 1:
                total_decisions += 1
                chosen_v0 = min(candidates, key=lambda it: (icount_orig.get(it, 0), it))
                if chosen_dm == chosen_v0:
                    same_as_v0_icount += 1
                else:
                    diff_from_v0 += 1
            return chosen_dm

        _dm.select_score_v2 = audit_score
        try:
            _dm.run_dm_mrc_from_prepared_v2(
                {
                    "db": sanitized_db,
                    "ris": unique_ris,
                    "sris": unique_sris,
                    "nsris": unique_nsris,
                    "rare_counts": rare_counts,
                    "icount": icount_dyn,
                    "state": state,
                },
                delta=delta, mode="score", alpha=a, beta=b, gamma=g, lam=l, dynamic=True,
            )
        finally:
            _dm.select_score_v2 = orig_sel

        rows.append({
            "dataset": name,
            "total_multi_item_decisions": total_decisions,
            "same_as_V0_Icount": same_as_v0_icount,
            "diff_from_V0_Icount": diff_from_v0,
        })
        print(
            f"  {name:15s} | multi_item_decisions={total_decisions} | "
            f"same_as_V0={same_as_v0_icount} | diff_from_V0={diff_from_v0}"
        )
    return rows


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report = {
        "check1_json_consistency": check1_json_consistency(),
        "check3_lazy_heap_isolation": check3_lazy_heap_isolation(),
        "check4_pareto_fborder_audit": check4_pareto_fborder_audit(),
        "check2_7_out_of_sample_weights": check2_7_out_of_sample_weights(),
        "check9_ge2_monotonic": check9_ge2_monotonic_check(),
        "check6_dm_incremental_ablation": check6_dm_incremental_ablation(),
        "check5_10_static_vs_remine_all6": check5_10_static_vs_remine_all6(),
    }
    out_p = os.path.join(RESULTS_DIR, "audit_checks_v2.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved full audit checks to: {out_p}")
