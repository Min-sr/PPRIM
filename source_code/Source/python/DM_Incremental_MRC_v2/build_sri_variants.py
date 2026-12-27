"""
Cải tiến 5: Dataset contribution (D) — Xây dựng bộ SRI đa dạng tại
reconstructed_datasets/sri_variants/:
  - |SRI| ∈ {10, 25, 50, 100}
  - |sri| ∈ {1, 2, 3} (và nhóm >= 2 cho Foodmart/Chainstore)
  - Nhiều seed (seed0..seed4)
"""

import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mrc_core_v2 import BASE_DIR, FROZEN_DIR, mine_rare_itemsets_apriori, read_itemsets

RAW_DIR = os.path.join(BASE_DIR, "data", "raw_datasets")
ORIG_CODE_DIR = os.path.join(BASE_DIR, "Source", "original_paper_code")
VARIANTS_DIR = os.path.join(FROZEN_DIR, "sri_variants")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance():
    """Thu thập SHA-256 dữ liệu gốc/đóng băng, nguồn ngưỡng (m, n) và ghi chú seed thực tế cho từng bộ."""
    specs = [
        ("Foodmart",   "foodmartFIM.txt",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart",   0.003, 0.006, 10,
         "Bài báo gốc không công bố (m, n); chọn [0.003, 0.006) trên dữ liệu SPMF đầy đủ (4,141 tx) cho 610 RIs, đủ mẫu cho 10 SRIs với HF=0, MC=0.0000.",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); có đủ 5 file seed0..seed4 và benchmark_summary.json chạy đủ 5 seed."),
        ("Mushrooms",  "mushrooms.txt",     "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms",  0.45,  0.65,  10,
         "MY_MAX.py (GitHub) dòng 113 dùng hệ số 0.6; chọn [0.45, 0.65) bao quanh vùng 0.6 (không đặt trực tiếp m=0.6) để thu 230 RIs và tái hiện MC≈0.46 gần Fig. 4(a) (~0.44-0.45).",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); có đủ 5 file seed0..seed4 và benchmark_summary.json chạy đủ 5 seed; kiểm chứng out-of-sample v2 (Mush_k10_seed1..2) đọc từ sri_variants/Mushrooms/."),
        ("Retail",     "retail.txt",        "Retail_m0.005_n0.01_sri25",      "Retail",     0.005, 0.01,  25,
         "Bài báo gốc không công bố (m, n); chọn [0.005, 0.01) trên dữ liệu SPMF (88,162 tx) thu 421 RIs và mốc đầu 25 SRIs như Fig. 4(c).",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); có đủ 5 file seed0..seed4 và benchmark_summary.json chạy đủ 5 seed."),
        ("T10I4D100K", "T10I4D100K.txt",    "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K", 0.01,  0.02,  10,
         "Bài báo gốc không công bố (m, n); chọn [0.01, 0.02) trên dữ liệu SPMF (100,000 tx) thu 230 RIs với 10 SRIs, MC=0.0045, ISS=0.9518.",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); thư mục đóng băng có 5 file seed0..seed4 nhưng benchmark_summary.json hiện chỉ chạy 1 seed (seed0)."),
        ("RecordLink", "RecordLink.txt",    "RecordLink_m0.014_n0.015_sri10", "RecordLink", 0.014, 0.015, 10,
         "Kế thừa trực tiếp ngưỡng m=0.014 từ MY_MIN.py dòng 111 (trans_num * 0.014); chọn cận trên n=0.015 để sinh 153 RIs và 10 SRIs.",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); thư mục đóng băng chỉ có 1 file seed0 và benchmark_summary.json chạy 1 seed (seed0); kiểm chứng out-of-sample v2 (RL_k10_seed0..4) đọc từ sri_variants/RecordLink/."),
        ("Chainstore", "chainstoreFIM.txt", "Chainstore_m0.009_n0.012_sri10", "Chainstore", 0.009, 0.012, 10,
         "Bài báo gốc không công bố (m, n); chọn [0.009, 0.012) trên dữ liệu SPMF (1,112,949 tx) để tái lập tốc độ ~72s gần Fig. 8(e) (~68s).",
         "seed0 dùng thống nhất cho cả 5 phiên bản (GitHub, 523_baseline, 523_optimized, v1, v2); thư mục đóng băng chỉ có 1 file seed0 và benchmark_summary.json chạy 1 seed (seed0)."),
    ]
    code_hashes = {
        "MRC-main/MY_MIN.py": _sha256_file(os.path.join(ORIG_CODE_DIR, "MY_MIN.py")),
        "MRC-main/MY_MAX.py": _sha256_file(os.path.join(ORIG_CODE_DIR, "MY_MAX.py")),
        "MRC/52300043_52300134.py": _sha256_file(os.path.join(BASE_DIR, "Source", "python", "MRC", "52300043_52300134.py")),
    }
    ds_prov = {}
    for name, raw_fn, folder, prefix, mf, nf, k, src_note, seed_note in specs:
        raw_p = os.path.join(RAW_DIR, raw_fn)
        d_p = os.path.join(FROZEN_DIR, folder, f"{prefix}_d.txt")
        r_p = os.path.join(FROZEN_DIR, folder, f"{prefix}_r.txt")
        raw_sha = _sha256_file(raw_p)
        frozen_d_sha = _sha256_file(d_p)
        seeds_sha = {}
        for s in range(5):
            sp = os.path.join(FROZEN_DIR, folder, f"{prefix}_sr_seed{s}.txt")
            if os.path.exists(sp):
                seeds_sha[f"seed{s}"] = _sha256_file(sp)
        entry = {
            "raw_file": f"MRC-main/{raw_fn}",
            "raw_sha256": raw_sha,
            "frozen_d_file": f"reconstructed_datasets/{folder}/{prefix}_d.txt",
            "frozen_d_sha256": frozen_d_sha,
            "raw_equals_frozen_d": raw_sha == frozen_d_sha,
            "frozen_r_sha256": _sha256_file(r_p),
            "frozen_sr_seeds_sha256": seeds_sha,
            "m": mf,
            "n": nf,
            "num_sri": k,
            "threshold_source": src_note,
            "seed_usage_note": seed_note,
        }
        if raw_sha != frozen_d_sha:
            entry["raw_equals_frozen_d_note"] = (
                "Khác byte do khoảng trắng cuối dòng và định dạng xuống dòng (LF -> CRLF); "
                "nội dung token của toàn bộ giao dịch giống hệt nhau."
            )
        ds_prov[name] = entry
    return {"code_sha256": code_hashes, "frozen_datasets_provenance": ds_prov}


def enrich_manifest_with_provenance():
    man_path = os.path.join(VARIANTS_DIR, "manifest.json")
    data = json.load(open(man_path, encoding="utf-8"))
    prov = collect_provenance()
    data["code_sha256"] = prov["code_sha256"]
    data["frozen_datasets_provenance"] = prov["frozen_datasets_provenance"]
    with open(man_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)
    print(f"Updated provenance in {man_path}")
    return data


def _save_itemsets(itemsets, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        for items in itemsets:
            fp.write(" ".join(map(str, items)) + "\n")


def build_all_sri_variants():
    os.makedirs(VARIANTS_DIR, exist_ok=True)
    manifest = []

    # 1. Các bộ gốc (cùng ngưỡng đã đóng băng) với đa dạng |SRI| ∈ {10, 25, 50, 100} & |sri| ∈ {1, 2, 3} & seed0..4
    frozen_specs = [
        ("Foodmart",   "Foodmart_m0.003_n0.006_sri10",   "Foodmart_r.txt"),
        ("Mushrooms",  "Mushrooms_m0.45_n0.65_sri10",    "Mushrooms_r.txt"),
        ("Retail",     "Retail_m0.005_n0.01_sri25",      "Retail_r.txt"),
        ("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",   "T10I4D100K_r.txt"),
        ("RecordLink", "RecordLink_m0.014_n0.015_sri10", "RecordLink_r.txt"),
        ("Chainstore", "Chainstore_m0.009_n0.012_sri10", "Chainstore_r.txt"),
    ]

    for name, folder, r_file in frozen_specs:
        RIs = read_itemsets(os.path.join(FROZEN_DIR, folder, r_file))
        ds_out = os.path.join(VARIANTS_DIR, name)
        os.makedirs(ds_out, exist_ok=True)

        # Đa dạng kích thước tập SRI: 10, 25, 50, 100 (trong giới hạn < |RI|)
        for k in (10, 25, 50, 100):
            if k >= len(RIs):
                continue
            for seed in range(5):
                rng = random.Random(seed)
                sris = rng.sample(RIs, k)
                fname = f"{name}_k{k}_seed{seed}.txt"
                _save_itemsets(sris, os.path.join(ds_out, fname))
                manifest.append({"dataset": name, "type": "size_sweep", "k": k, "seed": seed, "file": fname})

        # Phân tầng theo độ dài |sri| ∈ {1, 2, 3} (k=10 nếu đủ ứng viên)
        for length in (1, 2, 3):
            cands = [r for r in RIs if len(r) == length]
            if len(cands) >= 10:
                for seed in range(5):
                    rng = random.Random(100 + seed)
                    sris = rng.sample(cands, 10)
                    fname = f"{name}_len{length}_k10_seed{seed}.txt"
                    _save_itemsets(sris, os.path.join(ds_out, fname))
                    manifest.append({"dataset": name, "type": "exact_len", "len": length, "k": 10, "seed": seed, "file": fname})

        # Tập |sri| >= 2
        cands_ge2 = [r for r in RIs if len(r) >= 2]
        if len(cands_ge2) >= 10:
            for seed in range(5):
                rng = random.Random(200 + seed)
                sris = rng.sample(cands_ge2, 10)
                fname = f"{name}_lenge2_k10_seed{seed}.txt"
                _save_itemsets(sris, os.path.join(ds_out, fname))
                manifest.append({"dataset": name, "type": "len_ge2", "k": 10, "seed": seed, "file": fname})

    # 2. Bổ sung ngưỡng (m, n) có nhiều mẫu dài >= 2 riêng cho Foodmart và Chainstore (Cải tiến 3)
    ge2_specs = [
        ("Foodmart_ge2",   "foodmartFIM.txt",   0.0005, 0.0015),
        ("Chainstore_ge2", "chainstoreFIM.txt", 0.001,  0.003),
    ]
    for name, raw_fn, mf, nf in ge2_specs:
        D = read_itemsets(os.path.join(RAW_DIR, raw_fn))
        ri_sups = mine_rare_itemsets_apriori(D, mf, nf)
        RIs = [sorted(r) for r in ri_sups.keys()]
        cands_ge2 = [r for r in RIs if len(r) >= 2]

        ds_out = os.path.join(VARIANTS_DIR, name)
        _save_itemsets(D, os.path.join(ds_out, f"{name}_d.txt"))
        _save_itemsets(RIs, os.path.join(ds_out, f"{name}_r.txt"))

        for k in (10, 25, 50):
            if k >= len(cands_ge2):
                continue
            for seed in range(5):
                rng = random.Random(seed)
                sris = rng.sample(cands_ge2, k)
                fname = f"{name}_lenge2_k{k}_seed{seed}.txt"
                _save_itemsets(sris, os.path.join(ds_out, fname))
                manifest.append({
                    "dataset": name, "m": mf, "n": nf, "type": "len_ge2", "k": k, "seed": seed, "file": fname,
                    "ri_total": len(RIs), "ri_ge2": len(cands_ge2),
                })

    man_path = os.path.join(VARIANTS_DIR, "manifest.json")
    prov = collect_provenance()
    with open(man_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "total_files": len(manifest),
                "code_sha256": prov["code_sha256"],
                "frozen_datasets_provenance": prov["frozen_datasets_provenance"],
                "items": manifest,
            },
            fp,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Đã tạo {len(manifest)} file biến thể SRI đa dạng tại {VARIANTS_DIR}")
    return manifest


if __name__ == "__main__":
    if "--provenance-only" in sys.argv:
        enrich_manifest_with_provenance()
    else:
        build_all_sri_variants()
