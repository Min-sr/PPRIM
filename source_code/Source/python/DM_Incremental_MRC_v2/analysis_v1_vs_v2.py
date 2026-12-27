"""
Tổng hợp kết quả thực nghiệm thực tế từ các file JSON đã chạy trên cả 5 phiên bản:
  1. GitHub (MY_MIN / MY_MAX)
  2. 523_baseline (tái hiện chuẩn, chưa tối ưu)
  3. 523_optimized (tái hiện chuẩn + tối ưu cấu trúc dữ liệu)
  4. v1 (DM_Incremental_MRC/: DM-MRC v1 + Incremental v1)
  5. v2 (DM_Incremental_MRC_v2/: F_border + tuned weights + SRI>=2 + Incremental v2)
Xuất file JSON tổng hợp comparison_v1_vs_v2.json và báo cáo Markdown comparison_v1_vs_v2.md.
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V1_DIR = os.path.join(BASE_DIR, "results", "python_v1")
V2_DIR = os.path.join(BASE_DIR, "Source", "python", "DM_Incremental_MRC_v2")
V2_RESULTS = os.path.join(BASE_DIR, "results", "python_v2")
FROZEN_DIR = os.path.join(BASE_DIR, "data", "reconstructed_datasets")


def load_3way_baseline():
    p = os.path.join(FROZEN_DIR, "full_3way_6datasets.json")
    return json.load(open(p, encoding="utf-8"))


def load_v1():
    merged_p = os.path.join(V1_DIR, "dm_incremental_results.json")
    if os.path.exists(merged_p):
        return json.load(open(merged_p, encoding="utf-8"))
    files = [
        "dm_incremental_Foodmart_Mushrooms.json",
        "dm_incremental_Retail_T10I4D100K.json",
        "dm_incremental_RecordLink.json",
        "dm_incremental_Chainstore.json",
    ]
    out = {"dm_mrc": [], "incremental": []}
    for f in files:
        d = json.load(open(os.path.join(V1_DIR, f), encoding="utf-8"))
        out["dm_mrc"].extend(d["dm_mrc"])
        out["incremental"].extend(d["incremental"])
    return out


def load_v2():
    out = {"dm_mrc_v2": [], "sri_ge2": [], "incremental_v2": []}
    for fn in sorted(os.listdir(V2_RESULTS)):
        if fn.startswith("dm_mrc_v2_") and fn.endswith(".json"):
            d = json.load(open(os.path.join(V2_RESULTS, fn), encoding="utf-8"))
            out["dm_mrc_v2"].extend(d.get("dm_mrc_v2", []))
            out["sri_ge2"].extend(d.get("sri_ge2", []))
            out["incremental_v2"].extend(d.get("incremental_v2", []))
    return out


def compare():
    three_way = load_3way_baseline()
    v1 = load_v1()
    v2 = load_v2()

    # Lập index nhanh cho từng dataset
    base_min_by_ds = {
        r["dataset"]: r for r in three_way["datasets"] if r["algo"] == "MRC-MIN"
    }
    v1_by_ds_var = {(r["dataset"], r["variant"]): r for r in v1["dm_mrc"]}
    v2_by_ds_var = {(r["dataset"], r["variant"]): r for r in v2["dm_mrc_v2"]}

    table1_dm = []
    md_lines = [
        "# Báo cáo đối chiếu thực nghiệm: GitHub vs 523_baseline vs 523_optimized vs v1 vs v2",
        "",
        "## 1. Bảng so sánh 5 phiên bản trên 6 bộ dữ liệu đóng băng (`seed0`, đủ 12 chỉ số)",
        "",
        "| Bộ dữ liệu | Phiên bản | HF | MC | AC | ISS | DSS | Edit count | Mod Tx (%) | Lost NSRI | Art RI | Runtime (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: |",
    ]

    datasets_order = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    for ds in datasets_order:
        if ds not in base_min_by_ds:
            continue
        r3 = base_min_by_ds[ds]
        entries = [
            ("GitHub MY_MIN", r3["GitHub"]),
            ("523_baseline (MIN)", r3["523_baseline"]),
            ("523_optimized (MIN)", r3["523_optimized"]),
        ]
        for tag, label in [
            ("V3_DM_MRC_Score", "v1 DM-MRC-Score"),
            ("V4_DM_MRC_Pareto", "v1 DM-MRC-Pareto"),
        ]:
            if (ds, tag) in v1_by_ds_var:
                entries.append((label, v1_by_ds_var[(ds, tag)]))
        for tag, label in [
            ("v2_Score_rare_active", "v2 DM-MRC-Score (rare_active)"),
            ("v2_Score_near_delta", "v2 DM-MRC-Score (near_delta)"),
            ("v2_Score_tuned", "v2 DM-MRC-Score (tuned 0.5,0.5,0.5,1.0)"),
            ("v2_Pareto_rare_active", "v2 DM-MRC-Pareto"),
        ]:
            if (ds, tag) in v2_by_ds_var:
                entries.append((label, v2_by_ds_var[(ds, tag)]))

        for idx, (ver_name, m) in enumerate(entries):
            ds_col = ds if idx == 0 else ""
            mod_s = f"{m.get('modified_tx', 0):,} ({m.get('modified_tx_pct', 0.0):.2f}%)"
            md_lines.append(
                f"| {ds_col} | {ver_name} | {m['HF']:.4f} | {m['MC']:.4f} | {m['AC']:.4f} | "
                f"{m['ISS']:.4f} | {m['DSS']:.4f} | {m['edit_count']:,} | {mod_s} | "
                f"{m.get('lost_nsri', 0)} | {m.get('artificial_ri', 0)} | {m['runtime']:.2f} |"
            )
            table1_dm.append({"dataset": ds, "version": ver_name, **m})

    # Bảng 2: Incremental v1 vs v2
    v1_inc = {(r["dataset"], r["delta_ratio"]): r for r in v1["incremental"]}
    v2_inc = {(r["dataset"], r["delta_ratio"]): r for r in v2["incremental_v2"]}
    md_lines.extend([
        "",
        "## 2. Bảng đối chiếu Incremental MRC v1 vs v2 (hybrid remine > 5%)",
        "",
        "| Bộ dữ liệu | ΔD | T_full | v1 T_inc (Speedup) | v2 T_inc (Speedup) | MC (full / v1_inc / v2_inc) | v2_remined |",
        "| :--- | :---: | ---: | ---: | ---: | :---: | :---: |",
    ])
    table2_inc = []
    for ds in datasets_order:
        for ratio in (0.01, 0.05, 0.10):
            r1 = v1_inc.get((ds, ratio))
            r2 = v2_inc.get((ds, ratio))
            if not r1 and not r2:
                continue
            tf = (r2 or r1)["t_full"]
            s1 = f"{r1['t_inc']:.2f}s ({r1['speedup_inc']:.1f}×)" if r1 else "—"
            s2 = f"{r2['t_inc']:.2f}s ({r2['speedup_inc']:.1f}×)" if r2 else "—"
            mc_f = (r2 or r1)["met_full"]["MC"]
            mc1 = f"{r1['met_inc']['MC']:.4f}" if r1 else "—"
            mc2 = f"{r2['met_inc']['MC']:.4f}" if r2 else "—"
            rem = str(r2.get("inc_remined")) if r2 else "—"
            md_lines.append(
                f"| {ds} | {int(ratio*100)}% | {tf:.2f}s | {s1} | {s2} | {mc_f:.4f} / {mc1} / {mc2} | {rem} |"
            )
            table2_inc.append({"dataset": ds, "delta_ratio": ratio, "v1": r1, "v2": r2})

    # Bảng 3: Grid search top 5
    grid_summary = {}
    for fn in ("grid_search_RecordLink_rare_active.json", "grid_search_RecordLink_near_delta.json"):
        gp = os.path.join(V2_RESULTS, fn)
        if os.path.exists(gp):
            gd = json.load(open(gp, encoding="utf-8"))
            grid_summary[fn] = {
                "v0_baseline": gd["v0_baseline"],
                "count_mc_le_v0_and_edits_lt_v0": gd["count_mc_le_v0_and_edits_lt_v0"],
                "count_mc_lt_v0": gd["count_mc_lt_v0"],
                "top5": gd["top5"],
                "pareto_frontier": gd["pareto_frontier"],
            }
            md_lines.extend([
                "",
                f"## 3. Grid search 108 tổ hợp — {fn}",
                f"- V0 baseline: MC={gd['v0_baseline']['MC']:.4f}, edits={gd['v0_baseline']['edit_count']}",
                f"- Số tổ hợp `MC <= V0 & edits < V0`: **{gd['count_mc_le_v0_and_edits_lt_v0']}** | `MC < V0`: **{gd['count_mc_lt_v0']}**",
                "",
                "| alpha | beta | gamma | lam | HF | MC | AC | ISS | DSS | Edit count |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
            ])
            for t in gd["top5"]:
                md_lines.append(
                    f"| {t['alpha']} | {t['beta']} | {t['gamma']} | {t['lam']} | {t['HF']:.4f} | "
                    f"{t['MC']:.4f} | {t['AC']:.4f} | {t['ISS']:.4f} | {t['DSS']:.4f} | {t['edit_count']} |"
                )

    # Bảng 4: SRI >= 2 trên Foodmart_ge2 / Chainstore_ge2
    if v2["sri_ge2"]:
        md_lines.extend([
            "",
            "## 4. Kết quả SRI dài >= 2 (Foodmart_ge2 & Chainstore_ge2)",
            "",
            "| Bộ dữ liệu | Biến thể | HF | MC | AC | ISS | DSS | Edit count | Runtime (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
        ])
        for r in v2["sri_ge2"]:
            md_lines.append(
                f"| {r['dataset']} | {r['variant']} | {r['HF']:.4f} | {r['MC']:.4f} | {r['AC']:.4f} | "
                f"{r['ISS']:.4f} | {r['DSS']:.4f} | {r['edit_count']} | {r['runtime']:.2f} |"
            )

    # Bảng 5..9: Bổ sung kết quả kiểm chứng từ audit_checks_v2.json (Task D)
    audit_path = os.path.join(V2_RESULTS, "audit_checks_v2.json")
    audit_data = json.load(open(audit_path, encoding="utf-8")) if os.path.exists(audit_path) else {}
    if audit_data:
        md_lines.extend([
            "",
            "## 5. Tách đóng góp cấu trúc dữ liệu: `523_optimized MRC-MIN` vs `MRC-MIN + lazy_heap`",
            "",
            "| Bộ dữ liệu | `523_opt` (s) | `MRC-MIN + lazy_heap` (s) | Speedup thuần lazy-heap | `exact_same_db` |",
            "| :--- | ---: | ---: | :---: | :---: |",
        ])
        for r in audit_data.get("check3_lazy_heap_isolation", []):
            md_lines.append(
                f"| {r['dataset']} | {r['t_523_opt']:.2f} | {r['t_lazy_heap_mrc_min']:.2f} | "
                f"**{r['speedup_lazy_heap_vs_523opt']:.2f}×** | {r['exact_same_db']} |"
            )

        md_lines.extend([
            "",
            "## 6. Kiểm chứng out-of-sample trọng số `(0.5, 0.5, 0.5, 1.0)` trên 11 tập SRI chưa thấy",
            "",
            "> Lưu ý: 108 tổ hợp chỉ grid search trên `RecordLink seed0`; dưới đây là kiểm chứng tổng quát hóa trên các seed/tập SRI chưa thấy.",
            "",
            "| Tập test | V0 (`MC / AC / ISS / ed`) | v2 default (`MC`) | v2 tuned (`MC / AC / ISS / ed`) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for r in audit_data.get("check2_7_out_of_sample_weights", []):
            v0, df, tu = r["V0"], r["v2_default"], r["v2_tuned"]
            md_lines.append(
                f"| {r['case']} | {v0['MC']:.4f} / {v0['AC']:.4f} / {v0['ISS']:.4f} / {v0['edit_count']} | "
                f"{df['MC']:.4f} | {tu['MC']:.4f} / {tu['AC']:.4f} / {tu['ISS']:.4f} / {tu['edit_count']} |"
            )

        c6 = audit_data.get("check6_dm_incremental_ablation", {})
        if c6:
            md_lines.extend([
                "",
                "## 7. Ablation `DM-Incremental v2` trên `RecordLink` (`RIs_base` thuần nhân quả, `static`)",
                "",
                "> Đính chính: con số `MC=0.3986 (1%)` và `0.4056 (5%)` ở Bảng 2 do `run_experiments_v2.py` truyền `RIs_union`. Dùng `RIs_base` cho kết quả chuẩn nhân quả bên dưới:",
                "",
                "| ΔD | `Inc (MIN+MIN)` (`MC / AC / ed`) | `DM_base + MIN_delta` (`MC / AC / ed`) | `DM-Incremental (DM+DM)` (`MC / AC / ed`) |",
                "| :---: | :---: | :---: | :---: |",
            ])
            for r in c6.get("ratios", []):
                a, b, c = r["Inc_MRC"], r["DM_base_Inc_delta"], r["DM_Incremental"]
                md_lines.append(
                    f"| {int(r['ratio']*100)}% | {a['MC']:.4f} / {a['AC']:.4f} / {a['edit_count']} | "
                    f"{b['MC']:.4f} / {b['AC']:.4f} / {b['edit_count']} | "
                    f"{c['MC']:.4f} / {c['AC']:.4f} / {c['edit_count']} |"
                )

        c4 = audit_data.get("check4_pareto_fborder_audit", {})
        c9 = audit_data.get("check9_ge2_monotonic", [])
        md_lines.extend([
            "",
            "## 8. Hai phát hiện cơ chế từ kiểm chứng (`Pareto` & `ge2`)",
            "",
        ])
        for fb_m, val in c4.items():
            md_lines.append(
                f"- **Pareto (`{fb_m}`) trên RecordLink:** `F_border` có được truyền vào `pareto_frontier_v2`, "
                f"nhưng qua {val['multi_cand_steps']} bước đa ứng viên chỉ có `{val['strict_pareto_wins']}` lần thắng Pareto đơn độc; "
                f"100% ({val['tiebreak_fallbacks']}/{val['multi_cand_steps']}) rơi về tie-break `icount` động."
            )
        for r in c9:
            md_lines.append(
                f"- **Hành vi trên `{r['dataset']}`:** có `{r['diff_from_V0_Icount']}/{r['total_multi_item_decisions']}` "
                f"quyết định chọn item KHÁC `V0`, nhưng do dữ liệu thưa rời rạc nên `MC/AC/ISS/edits` cuối cùng trùng `V0`."
            )

    out_json = os.path.join(V2_RESULTS, "comparison_v1_vs_v2.json")
    out_md = os.path.join(V2_RESULTS, "comparison_v1_vs_v2.md")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "table1_5versions": table1_dm,
                "table2_incremental": table2_inc,
                "grid_search": grid_summary,
                "sri_ge2": v2["sri_ge2"],
                "audit_checks": audit_data,
            },
            fp, indent=2, ensure_ascii=False,
        )
    with open(out_md, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md_lines) + "\n")
    print(f"Saved comparison JSON: {out_json}")
    print(f"Saved comparison MD:   {out_md}")


if __name__ == "__main__":
    os.makedirs(V2_RESULTS, exist_ok=True)
    compare()
