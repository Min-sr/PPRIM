"""
Quy trình tái lập và đối chiếu thực nghiệm chuẩn hóa (đóng băng code, dữ liệu, 5 tập SRI cố định):
1. Đóng băng & in mã băm SHA-256 của code GitHub gốc, code 52300043_52300134.py và file dữ liệu.
2. Sinh và lưu cố định 5 tập SRI ra file (*_sr_seed{s}.txt) để mọi phiên bản chạy trên CÙNG tập SRI.
3. Chạy đối chiếu GitHub (MY_MIN/MY_MAX) và 52300043 (MRC-MIN/MRC-MAX) trên cùng các file đó.
4. Báo cáo đầy đủ: Trung bình (Mean), Độ lệch chuẩn (Std), Min–Max, Best (tham khảo) và Runtime.
"""

import hashlib
import importlib.util
import json
import math
import os
import random
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MRC_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_datasets")
ORIG_CODE_DIR = os.path.join(BASE_DIR, "Source", "original_paper_code")
OUT_DATASETS_DIR = os.path.join(BASE_DIR, "data", "reconstructed_datasets")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_reimpl():
    spec = importlib.util.spec_from_file_location(
        "reimpl", os.path.join(MRC_DIR, "52300043_52300134.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_github_func(filename):
    path = os.path.join(ORIG_CODE_DIR, filename)
    with open(path, "r", encoding="utf-8") as fp:
        src = fp.read().split("D1 = read_itemsets")[0]
    ns = {}
    exec(src, ns)
    return ns["lt_max"]


def save_itemsets(itemsets, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        for items in itemsets:
            fp.write(" ".join(map(str, items)) + "\n")


def prepare_frozen_sri_files(name, raw_filename, min_freq, max_freq, num_sri, seeds=(0, 1, 2, 3, 4)):
    """
    Sinh và đóng băng 1 bộ (*_d.txt, *_r.txt) cùng 5 file *_sr_seed{s}.txt cố định.
    Mọi thuật toán khi benchmark đều đọc lại từ đúng các file đã đóng băng này.
    """
    reimpl = _load_reimpl()
    raw_path = os.path.join(RAW_DIR, raw_filename)
    D = reimpl.read_itemsets(raw_path)
    orig_ri_sups = reimpl.mine_rare_itemsets_apriori(D, min_freq, max_freq)
    RIs = [sorted(r) for r in orig_ri_sups.keys()]

    if num_sri >= len(RIs):
        raise ValueError(f"{name}: num_sri={num_sri} >= |RI|={len(RIs)}")

    ds_dir = os.path.join(OUT_DATASETS_DIR, f"{name}_m{min_freq}_n{max_freq}_sri{num_sri}")
    d_path = os.path.join(ds_dir, f"{name}_d.txt")
    r_path = os.path.join(ds_dir, f"{name}_r.txt")

    if not os.path.exists(d_path):
        save_itemsets(D, d_path)
    if not os.path.exists(r_path):
        save_itemsets(RIs, r_path)

    sr_paths = []
    for seed in seeds:
        sr_path = os.path.join(ds_dir, f"{name}_sr_seed{seed}.txt")
        if not os.path.exists(sr_path):
            rng = random.Random(seed)
            SRIs = rng.sample(RIs, num_sri)
            save_itemsets(SRIs, sr_path)
        sr_paths.append((seed, sr_path))

    return ds_dir, d_path, r_path, sr_paths, orig_ri_sups


def _stats(values):
    n = len(values)
    mean_v = sum(values) / n
    var_v = sum((v - mean_v) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    std_v = math.sqrt(var_v)
    return mean_v, std_v, min(values), max(values)


def run_frozen_benchmark(name, raw_filename, min_freq, max_freq, num_sri, seeds=(0, 1, 2, 3, 4)):
    reimpl = _load_reimpl()
    gh_min = _load_github_func("MY_MIN.py")
    gh_max = _load_github_func("MY_MAX.py")

    ds_dir, d_path, r_path, sr_paths, orig_ri_sups = prepare_frozen_sri_files(
        name, raw_filename, min_freq, max_freq, num_sri, seeds
    )

    D = reimpl.read_itemsets(d_path)
    RIs = reimpl.read_itemsets(r_path)
    delta = len(D) * min_freq

    print("=" * 92)
    print(f"DATASET: {name} | |D|={len(D)} | [m={min_freq}, n={max_freq}) | |RI|={len(RIs)} | |SRI|={num_sri} | delta={delta:.2f}")
    print(f"Frozen dir: {ds_dir}")
    print(f"SHA256(16): {name}_d={sha256_file(d_path)} | {name}_r={sha256_file(r_path)}")
    print("SHA256 SRIs:", ", ".join(f"seed{s}={sha256_file(p)}" for s, p in sr_paths))
    print("=" * 92)

    algos = [
        ("GitHub MY_MIN", gh_min),
        ("GitHub MY_MAX", gh_max),
        ("52300043 MRC-MIN", reimpl.mrc_min),
        ("52300043 MRC-MAX", reimpl.mrc_max),
    ]

    summary = {}
    for label, fn in algos:
        records = []
        for seed, sr_path in sr_paths:
            SRIs = reimpl.read_itemsets(sr_path)
            D_copy = [t.copy() for t in D]
            t0 = time.perf_counter()
            san = fn(D_copy, RIs, SRIs, delta)
            dt = time.perf_counter() - t0
            san_ri = reimpl.mine_rare_itemsets_apriori(san, min_freq, max_freq)
            met = reimpl.evaluate_sanitization(D, san, orig_ri_sups, san_ri, SRIs)
            met["time"] = dt
            met["seed"] = seed
            records.append(met)

        algo_stats = {}
        for key in ("HF", "MC", "AC", "ISS", "DSS", "time"):
            vals = [r[key] for r in records if r[key] is not None]
            mean_v, std_v, min_v, max_v = _stats(vals)
            algo_stats[key] = {
                "mean": mean_v,
                "std": std_v,
                "min": min_v,
                "max": max_v,
                "per_seed": vals,
            }

        best_rec = min(records, key=lambda r: (r["MC"], -r["ISS"]))
        summary[label] = {"stats": algo_stats, "best_by_MC": best_rec, "records": records}

        mc_s = algo_stats["MC"]
        ac_s = algo_stats["AC"]
        iss_s = algo_stats["ISS"]
        dss_s = algo_stats["DSS"]
        t_s = algo_stats["time"]
        print(
            f"  {label:17s} | "
            f"MC={mc_s['mean']:.4f}±{mc_s['std']:.4f} [{mc_s['min']:.4f}, {mc_s['max']:.4f}] | "
            f"AC={ac_s['mean']:.4f}±{ac_s['std']:.4f} | "
            f"ISS={iss_s['mean']:.4f}±{iss_s['std']:.4f} | "
            f"DSS={dss_s['mean']:.4f} | "
            f"t={t_s['mean']:.3f}s"
        )

    out_json = os.path.join(ds_dir, "benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f"Đã lưu báo cáo chi tiết tại: {out_json}\n")
    return summary


if __name__ == "__main__":
    print("CODE SHA256(16):",
          f"MY_MIN={sha256_file(os.path.join(ORIG_CODE_DIR, 'MY_MIN.py'))}",
          f"MY_MAX={sha256_file(os.path.join(ORIG_CODE_DIR, 'MY_MAX.py'))}",
          f"52300043={sha256_file(os.path.join(MRC_DIR, '52300043_52300134.py'))}\n")

    run_frozen_benchmark("Foodmart", "foodmartFIM.txt", min_freq=0.003, max_freq=0.006, num_sri=10, seeds=(0, 1, 2, 3, 4))
    run_frozen_benchmark("Mushrooms", "mushrooms.txt", min_freq=0.45, max_freq=0.65, num_sri=10, seeds=(0, 1, 2, 3, 4))
