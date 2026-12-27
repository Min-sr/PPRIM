"""
verify_r0_r1_r2_r3.py — Thí nghiệm cô lập ma trận 2×2 (R0 / R1 / R2 / R3) + đối chiếu GitHub (MY_MIN/MY_MAX).

Ma trận 2×2:
  - R0: 523_repro.py          (Sửa 6 sai lệch | Không phá hòa | Không tối ưu cấu trúc dữ liệu) -> Baseline chuẩn
  - R1: 523_tiebreak_only.py  (Sửa 6 sai lệch | Có phá hòa    | Không tối ưu cấu trúc dữ liệu) -> Cô lập phá hòa (S)
  - R2: 523_optstruct_only.py (Sửa 6 sai lệch | Không phá hòa | Có tối ưu cấu trúc dữ liệu)    -> Cô lập cấu trúc dữ liệu (S)
  - R3: 52300043_52300134.py  (Sửa 6 sai lệch | Có phá hòa    | Có tối ưu cấu trúc dữ liệu)    -> Nền tổng hợp cho DM-MRC & Incremental

Kết quả lưu vào: reconstructed_datasets/r0_r1_r2_r3_isolation.json
"""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MRC_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_datasets")
ORIG_CODE_DIR = os.path.join(BASE_DIR, "Source", "original_paper_code")
FROZEN_DIR = os.path.join(BASE_DIR, "data", "reconstructed_datasets")
OUT_JSON = os.path.join(FROZEN_DIR, "r0_r1_r2_r3_isolation.json")

DATASET_CONFIGS = [
    ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_d.txt",   "Foodmart_r.txt",   "Foodmart_sr_seed0.txt",   0.003, 0.006),
    ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_d.txt",  "Mushrooms_r.txt",  "Mushrooms_sr_seed0.txt",  0.45,  0.65),
    ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_d.txt",     "Retail_r.txt",     "Retail_sr_seed0.txt",     0.005, 0.01),
    ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01,  0.02),
    ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
    ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012),
]

METRIC_KEYS = ["HF", "MC", "AC", "ISS", "DSS", "edit_count", "modified_tx", "lost_nsri", "artificial_ri"]


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_github(filename):
    path = os.path.join(ORIG_CODE_DIR, filename)
    src = open(path, "r", encoding="utf-8").read().split("D1 = read_itemsets")[0]
    ns = {}
    exec(src, ns)
    return ns["lt_max"]


def _canonical_db(db):
    return [sorted(t) for t in db]


def _eval_fast(opt_mod, orig_db, san_db, orig_ri_sups, sris, min_freq, max_freq):
    san_ri_sups = opt_mod.mine_rare_itemsets_apriori(san_db, min_freq, max_freq)
    met = opt_mod.evaluate_sanitization(orig_db, san_db, orig_ri_sups, san_ri_sups, sris)
    sri_set = {frozenset(s) for s in sris}
    orig_ri = set(orig_ri_sups.keys())
    san_ri = set(san_ri_sups.keys())
    nsri = orig_ri - sri_set
    nsri_prime = san_ri - sri_set
    edit_count = sum(len(o) - len(s) for o, s in zip(orig_db, san_db))
    modified_tx = sum(1 for o, s in zip(orig_db, san_db) if set(o) != set(s))
    return {
        "HF": met["HF"],
        "MC": met["MC"],
        "AC": met["AC"],
        "ISS": met["ISS"],
        "DSS": met["DSS"],
        "edit_count": edit_count,
        "modified_tx": modified_tx,
        "modified_tx_pct": 100.0 * modified_tx / len(orig_db),
        "lost_nsri": len(nsri - nsri_prime),
        "artificial_ri": len(nsri_prime - nsri),
        "unhidden_sri": len(sri_set & san_ri),
    }


def _count_ties_on_run(opt_mod, database, rare_itemsets, sensitive_rare_itemsets, delta, mode="min"):
    """Đếm số bước hòa giao dịch (Rcount) và hòa item (Icount) khi chạy R1/R3 (không đổi logic)."""
    sanitized_db, unique_ris, unique_sris, _ = opt_mod.validate_inputs(
        database, rare_itemsets, sensitive_rare_itemsets, delta, strict=True
    )
    rare_sets = opt_mod._to_frozensets(unique_ris)
    if mode == "min":
        icount = opt_mod.calculate_Icount_MRC_MIN(unique_ris)
    else:
        icount = opt_mod.calculate_Icount_MRC_MAX(unique_ris, unique_sris)
    rare_counts = opt_mod.precompute_rare_counts(sanitized_db, rare_sets)
    index_table = {k: set(v) for k, v in opt_mod.build_index_table(sanitized_db, unique_sris).items()}
    supports = opt_mod.compute_supports(unique_sris, sanitized_db)

    total_steps = 0
    tx_tie_steps = 0
    tx_tie_max_group = 1
    item_tie_steps = 0
    item_steps_multi = 0

    for sri in unique_sris:
        sri_key = tuple(sri)
        while supports[sri_key] >= delta:
            candidates = index_table.get(sri_key)
            if not candidates:
                break
            total_steps += 1
            best_rc = min(rare_counts[i] for i in candidates)
            tied_tx = sum(1 for i in candidates if rare_counts[i] == best_rc)
            if tied_tx > 1:
                tx_tie_steps += 1
                if tied_tx > tx_tie_max_group:
                    tx_tie_max_group = tied_tx
            victim_idx = opt_mod.select_victim_transaction(candidates, rare_counts)
            victim_trans = sanitized_db[victim_idx]

            if len(sri) > 1:
                item_steps_multi += 1
                vals = [icount.get(it, 0) for it in sri]
                best_ic = min(vals) if mode == "min" else max(vals)
                if sum(1 for v in vals if v == best_ic) > 1:
                    item_tie_steps += 1

            victim_item = (
                min(sri, key=lambda it: (icount.get(it, 0), it))
                if mode == "min"
                else max(sri, key=lambda it: (icount.get(it, 0), it))
            )
            if victim_item not in victim_trans:
                candidates.remove(victim_idx)
                supports[sri_key] = len(candidates)
                continue
            victim_trans.remove(victim_item)
            rare_counts[victim_idx] = opt_mod.compute_Rcount_single(victim_trans, rare_sets)
            for other_key, idx_set in index_table.items():
                if victim_item in other_key and victim_idx in idx_set:
                    idx_set.remove(victim_idx)
                    supports[other_key] -= 1

    return {
        "total_steps": total_steps,
        "tx_tie_steps": tx_tie_steps,
        "tx_tie_pct": 100.0 * tx_tie_steps / total_steps if total_steps else 0.0,
        "tx_tie_max_group": tx_tie_max_group,
        "item_steps_multi": item_steps_multi,
        "item_tie_steps": item_tie_steps,
    }


def _run_table1_4(r0, r1, r2, r3, gh_min, gh_max):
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
    orig_ri = r3.mine_rare_itemsets_apriori(D_orig, 0.3, 0.5)
    RIs = [sorted(r) for r in orig_ri.keys()]
    SRIs = [["d"], ["a", "c"], ["b", "k"]]
    delta = 3
    expected_t4 = [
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

    runners = [
        ("GitHub_MY_MIN", "MRC-MIN", lambda: gh_min(copy.deepcopy(D_orig), RIs, SRIs, delta)),
        ("R0_repro",      "MRC-MIN", lambda: r0.mrc_min(D_orig, RIs, SRIs, delta)),
        ("R1_tiebreak",   "MRC-MIN", lambda: r1.run_523_tiebreak_only(r3, D_orig, RIs, SRIs, delta, "min")),
        ("R2_optstruct",  "MRC-MIN", lambda: r2.mrc_min(D_orig, RIs, SRIs, delta)),
        ("R3_combined",   "MRC-MIN", lambda: r3.mrc_min(D_orig, RIs, SRIs, delta)),
        ("GitHub_MY_MAX", "MRC-MAX", lambda: gh_max(copy.deepcopy(D_orig), RIs, SRIs, delta)),
        ("R0_repro",      "MRC-MAX", lambda: r0.mrc_max(D_orig, RIs, SRIs, delta)),
        ("R1_tiebreak",   "MRC-MAX", lambda: r1.run_523_tiebreak_only(r3, D_orig, RIs, SRIs, delta, "max")),
        ("R2_optstruct",  "MRC-MAX", lambda: r2.mrc_max(D_orig, RIs, SRIs, delta)),
        ("R3_combined",   "MRC-MAX", lambda: r3.mrc_max(D_orig, RIs, SRIs, delta)),
    ]

    out = []
    print("=" * 90)
    print("1. KIỂM CHỨNG TABLE 1-4 (GitHub vs R0 / R1 / R2 / R3)")
    print("=" * 90)
    for ver, algo, fn in runners:
        san = fn()
        met = _eval_fast(r3, D_orig, san, orig_ri, SRIs, 0.3, 0.5)
        diffs_t4 = [
            {"tid": f"T{i+1}", "got": sorted(set(san[i])), "expected": sorted(expected_t4[i])}
            for i in range(len(expected_t4))
            if set(san[i]) != expected_t4[i]
        ]
        match_t4 = (len(diffs_t4) == 0) if algo == "MRC-MIN" else None
        row = {"version": ver, "algo": algo, "match_table4": match_t4, "diffs_vs_table4": diffs_t4 if algo == "MRC-MIN" else [], **met}
        out.append(row)
        print(
            f"  {ver:14s} | {algo:7s} | match_T4={str(match_t4):5s} | "
            f"HF={met['HF']:.4f} MC={met['MC']:.4f} AC={met['AC']:.4f} ISS={met['ISS']:.4f} DSS={met['DSS']:.4f} edits={met['edit_count']}"
        )
    ties_min = _count_ties_on_run(r3, D_orig, RIs, SRIs, delta, "min")
    ties_max = _count_ties_on_run(r3, D_orig, RIs, SRIs, delta, "max")
    print(f"  Ties on Table 1-4: MRC-MIN={ties_min} | MRC-MAX={ties_max}")
    return {"rows": out, "ties_table1_4": {"MRC-MIN": ties_min, "MRC-MAX": ties_max}}


def _hashseed_stability_probe(datasets_to_probe):
    """Kiểm chứng tính bất ổn của R2 (set, KHÔNG phá hòa) vs tính tất định của R3 (set, CÓ phá hòa) qua 5 PYTHONHASHSEED."""
    seeds = [0, 1, 7, 42, 2026]
    worker = r"""
import hashlib, json, os, sys, importlib.util
MRC_DIR = sys.argv[1]
folder, df, rf, sf, mf, nf = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6]), float(sys.argv[7])
def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
r2 = load('r2', os.path.join(MRC_DIR, '523_optstruct_only.py'))
r3 = load('r3', os.path.join(MRC_DIR, '52300043_52300134.py'))
D = r3.read_itemsets(os.path.join(folder, df))
RIs = r3.read_itemsets(os.path.join(folder, rf))
SRIs = r3.read_itemsets(os.path.join(folder, sf))
delta = len(D) * mf
def sig(db):
    h = hashlib.sha256()
    for t in db:
        h.update((' '.join(sorted(t)) + '\n').encode('utf-8'))
    return h.hexdigest()[:16]
s2 = r2.mrc_min(D, RIs, SRIs, delta)
s3 = r3.mrc_min(D, RIs, SRIs, delta)
orig_ri = {frozenset(r): 0 for r in RIs}
ed2 = sum(len(o)-len(s) for o,s in zip(D,s2))
ed3 = sum(len(o)-len(s) for o,s in zip(D,s3))
print(json.dumps({'r2_sig': sig(s2), 'r3_sig': sig(s3), 'r2_edits': ed2, 'r3_edits': ed3, 'r2_eq_r3': [sorted(t) for t in s2] == [sorted(t) for t in s3]}))
"""
    results = []
    print("\n" + "=" * 90)
    print("2. KIỂM CHỨNG ỔN ĐỊNH QUA PYTHONHASHSEED (R2 không phá hòa vs R3 có phá hòa)")
    print("=" * 90)
    for ds, sub, df, rf, sf, mf, nf in datasets_to_probe:
        folder = os.path.join(FROZEN_DIR, sub)
        per_seed = []
        for sd in seeds:
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = str(sd)
            p = subprocess.run(
                [sys.executable, "-B", "-c", worker, MRC_DIR, folder, df, rf, sf, str(mf), str(nf)],
                capture_output=True, text=True, env=env, check=True,
            )
            row = json.loads(p.stdout.strip())
            row["hashseed"] = sd
            per_seed.append(row)
        r2_unique_sigs = len({x["r2_sig"] for x in per_seed})
        r3_unique_sigs = len({x["r3_sig"] for x in per_seed})
        r2_eq_r3_count = sum(1 for x in per_seed if x["r2_eq_r3"])
        results.append({
            "dataset": ds,
            "seeds": seeds,
            "r2_unique_outputs": r2_unique_sigs,
            "r3_unique_outputs": r3_unique_sigs,
            "r2_matches_r3_seeds": r2_eq_r3_count,
            "per_seed": per_seed,
        })
        print(
            f"  {ds:10s} | R2 unique DBs={r2_unique_sigs}/{len(seeds)} | "
            f"R3 unique DBs={r3_unique_sigs}/{len(seeds)} | R2==R3 in {r2_eq_r3_count}/{len(seeds)} seeds"
        )
    return results


def _run_matrix_6datasets(r0, r1, r2, r3, include_github=False):
    """Chạy cô lập R0 vs R1 vs R2 vs R3 trên cả 6 bộ dữ liệu đóng băng (MRC-MIN & MRC-MAX)."""
    print("\n" + "=" * 90)
    print("3. MA TRẬN CÔ LẬP R0 / R1 / R2 / R3 TRÊN 6 BỘ DỮ LIỆU ĐÓNG BĂNG")
    print("=" * 90)
    rows = []
    for ds, sub, df, rf, sf, mf, nf in DATASET_CONFIGS:
        folder = os.path.join(FROZEN_DIR, sub)
        D = r3.read_itemsets(os.path.join(folder, df))
        RIs = r3.read_itemsets(os.path.join(folder, rf))
        SRIs = r3.read_itemsets(os.path.join(folder, sf))
        delta = len(D) * mf
        orig_ri_sups = r3.mine_rare_itemsets_apriori(D, mf, nf)

        for algo, mode in (("MRC-MIN", "min"), ("MRC-MAX", "max")):
            # R0: baseline chuẩn (không phá hòa, không tối ưu cấu trúc)
            t0 = time.perf_counter()
            db_r0 = r0.mrc_min(D, RIs, SRIs, delta) if mode == "min" else r0.mrc_max(D, RIs, SRIs, delta)
            t_r0 = time.perf_counter() - t0
            m_r0 = _eval_fast(r3, D, db_r0, orig_ri_sups, SRIs, mf, nf)

            # R1: R0 + phá hòa tất định
            t0 = time.perf_counter()
            db_r1 = r1.run_523_tiebreak_only(r3, D, RIs, SRIs, delta, mode)
            t_r1 = time.perf_counter() - t0
            m_r1 = _eval_fast(r3, D, db_r1, orig_ri_sups, SRIs, mf, nf)

            # R2: R0 + tối ưu cấu trúc dữ liệu (không phá hòa)
            t0 = time.perf_counter()
            db_r2 = r2.mrc_min(D, RIs, SRIs, delta) if mode == "min" else r2.mrc_max(D, RIs, SRIs, delta)
            t_r2 = time.perf_counter() - t0
            m_r2 = _eval_fast(r3, D, db_r2, orig_ri_sups, SRIs, mf, nf)

            # R3: R0 + phá hòa + tối ưu cấu trúc dữ liệu
            t0 = time.perf_counter()
            db_r3 = r3.mrc_min(D, RIs, SRIs, delta) if mode == "min" else r3.mrc_max(D, RIs, SRIs, delta)
            t_r3 = time.perf_counter() - t0
            m_r3 = _eval_fast(r3, D, db_r3, orig_ri_sups, SRIs, mf, nf)

            ties = _count_ties_on_run(r3, D, RIs, SRIs, delta, mode)

            c_r0, c_r1, c_r2, c_r3 = _canonical_db(db_r0), _canonical_db(db_r1), _canonical_db(db_r2), _canonical_db(db_r3)
            r1_eq_r0 = (c_r1 == c_r0)
            r2_eq_r0 = (c_r2 == c_r0)
            r3_eq_r1 = (c_r3 == c_r1)
            max_diff_r1_r0 = max(abs(m_r1[k] - m_r0[k]) for k in METRIC_KEYS)
            max_diff_r2_r0 = max(abs(m_r2[k] - m_r0[k]) for k in METRIC_KEYS)
            max_diff_r3_r1 = max(abs(m_r3[k] - m_r1[k]) for k in METRIC_KEYS)

            rec = {
                "dataset": ds,
                "algo": algo,
                "n_tx": len(D),
                "n_ri": len(RIs),
                "n_sri": len(SRIs),
                "delta": delta,
                "ties": ties,
                "R0": {**m_r0, "runtime": t_r0},
                "R1": {**m_r1, "runtime": t_r1},
                "R2": {**m_r2, "runtime": t_r2},
                "R3": {**m_r3, "runtime": t_r3},
                "exact_same_db": {
                    "R1_eq_R0": r1_eq_r0,
                    "R2_eq_R0": r2_eq_r0,
                    "R3_eq_R1": r3_eq_r1,
                },
                "max_metric_diff": {
                    "R1_vs_R0": max_diff_r1_r0,
                    "R2_vs_R0": max_diff_r2_r0,
                    "R3_vs_R1": max_diff_r3_r1,
                },
                "speedup": {
                    "R2_vs_R0": t_r0 / t_r2 if t_r2 > 0 else 0.0,
                    "R3_vs_R1": t_r1 / t_r3 if t_r3 > 0 else 0.0,
                    "R3_vs_R0": t_r0 / t_r3 if t_r3 > 0 else 0.0,
                },
            }
            rows.append(rec)
            print(
                f"  {ds:10s} {algo:7s} | R0={t_r0:6.2f}s R1={t_r1:6.2f}s R2={t_r2:6.2f}s R3={t_r3:6.2f}s | "
                f"R2/R0={rec['speedup']['R2_vs_R0']:.2f}x R3/R1={rec['speedup']['R3_vs_R1']:.2f}x | "
                f"eq(R1=R0:{r1_eq_r0}, R2=R0:{r2_eq_r0}, R3=R1:{r3_eq_r1}) | "
                f"ties={ties['tx_tie_steps']}/{ties['total_steps']} ({ties['tx_tie_pct']:.1f}%)"
            )
    return rows


def main():
    r0 = _load_mod("r0_repro", os.path.join(MRC_DIR, "523_repro.py"))
    r1 = _load_mod("r1_tiebreak", os.path.join(MRC_DIR, "523_tiebreak_only.py"))
    r2 = _load_mod("r2_optstruct", os.path.join(MRC_DIR, "523_optstruct_only.py"))
    r3 = _load_mod("r3_opt", os.path.join(MRC_DIR, "52300043_52300134.py"))
    gh_min = _load_github("MY_MIN.py")
    gh_max = _load_github("MY_MAX.py")

    t14 = _run_table1_4(r0, r1, r2, r3, gh_min, gh_max)
    # Hashseed stability probe on 5 datasets (skipping Chainstore to save time, or include if needed)
    probe = _hashseed_stability_probe(DATASET_CONFIGS[:5])
    matrix = _run_matrix_6datasets(r0, r1, r2, r3)

    payload = {
        "generated_by": "MRC/verify_r0_r1_r2_r3.py",
        "matrix_legend": {
            "R0": "523_repro.py (sửa 6 sai lệch, không phá hòa, không tối ưu cấu trúc dữ liệu)",
            "R1": "523_tiebreak_only.py (R0 + phá hòa tất định)",
            "R2": "523_optstruct_only.py (R0 + tối ưu cấu trúc dữ liệu frozenset/set)",
            "R3": "52300043_52300134.py (R0 + phá hòa + tối ưu cấu trúc dữ liệu)",
        },
        "table1_4": t14,
        "hashseed_stability_probe": probe,
        "datasets_6_matrix": matrix,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
