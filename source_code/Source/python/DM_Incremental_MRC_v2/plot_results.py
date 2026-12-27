"""
Sinh toàn bộ biểu đồ thực nghiệm (PNG 300 dpi + PDF) trực tiếp từ các file JSON kết quả thật.
Chỉ dùng matplotlib + numpy (không phụ thuộc seaborn).
Lưu vào: DM_Incremental_MRC_v2/results_v2/figures/
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_V2 = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(BASE_V2)))
RESULTS_DIR = os.path.join(BASE_DIR, "results", "python_v2")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
})


def _save_fig(fig, stem):
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_p}")


def plot_fig3_runtime_5versions(comp, r0_iso):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    lookup = {(r["dataset"], r["version"]): r["runtime"] for r in comp["table1_5versions"]}
    # Cùng một phiên đo (comparison_v1_vs_v2.json) để so sánh thời gian công bằng;
    # so sánh tốc độ cô lập R0 vs R3 cùng phiên xem Hình fig_r0_r1_r2_r3_isolation.png.
    series = [
        ("R1 — MRC-MIN (+Phá hòa)", [lookup[(ds, "523_baseline (MIN)")] for ds in datasets], "#e67e22", True),
        ("R3 — MRC-MIN (Tổng hợp)", [lookup[(ds, "523_optimized (MIN)")] for ds in datasets], "#2980b9", True),
        ("DM-MRC v1", [lookup[(ds, "v1 DM-MRC-Score")] for ds in datasets], "#8e44ad", False),
        ("DM-MRC v2 (Tuned)", [lookup[(ds, "v2 DM-MRC-Score (tuned 0.5,0.5,0.5,1.0)")] for ds in datasets], "#27ae60", True),
    ]
    x = np.arange(len(datasets))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    for i, (label, vals, col, force_lbl) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=col, edgecolor="black", linewidth=0.4)
        for b, v in zip(bars, vals):
            if v >= 10 or force_lbl:
                ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}s" if v >= 1 else f"{v:.2f}s",
                        ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.08, 280)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Thời gian chạy (giây, thang log)")
    ax.set_title("So sánh thời gian chạy 4 phiên bản hợp lệ (cùng phiên đo, seed0)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, loc="upper left")
    _save_fig(fig, "fig3_runtime_5versions")


def plot_fig4_quality_5versions(comp, r0_iso):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    r0_m = {r["dataset"]: r["R0"] for r in r0_iso["datasets_6_matrix"] if r["algo"] == "MRC-MIN"}
    lookup = {(r["dataset"], r["version"]): r for r in comp["table1_5versions"]}
    ver_list = [
        ("R0 — MRC-MIN (Gốc chuẩn)", "#2980b9", lambda ds, mk: r0_m[ds][mk]),
        ("DM-MRC v1", "#8e44ad", lambda ds, mk: lookup[(ds, "v1 DM-MRC-Score")][mk]),
        ("DM-MRC v2 (Tuned)", "#27ae60", lambda ds, mk: lookup[(ds, "v2 DM-MRC-Score (tuned 0.5,0.5,0.5,1.0)")][mk]),
    ]
    metrics = [("MC", "Missing Cost (MC) ↓"), ("AC", "Artificial Cost (AC) ↓"), ("ISS", "Itemset Support Similarity (ISS) ↑")]
    x = np.arange(len(datasets))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (mkey, mtitle) in zip(axes, metrics):
        for i, (vlabel, col, getter) in enumerate(ver_list):
            vals = [getter(ds, mkey) for ds in datasets]
            ax.bar(x + (i - 1) * width, vals, width, label=vlabel, color=col, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=20, ha="right")
        ax.set_title(mtitle)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper left", fontsize=8.2)
    fig.suptitle("Chất lượng làm sạch: R0 (Gốc chuẩn) vs DM-MRC v1 vs DM-MRC v2 (seed0)", y=1.02)
    plt.tight_layout()
    _save_fig(fig, "fig4_quality_metrics_5versions")


def plot_fig5_lazy_heap_speedup(audit):
    rows = audit["check3_lazy_heap_isolation"]
    datasets = [r["dataset"] for r in rows]
    speedups = [r["speedup_lazy_heap_vs_523opt"] for r in rows]
    t_opt = [r["t_523_opt"] for r in rows]
    t_heap = [r["t_lazy_heap_mrc_min"] for r in rows]

    x = np.arange(len(datasets))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    w = 0.35
    ax1.bar(x - w/2, t_opt, w, label="R3 — MRC-MIN (Tổng hợp)", color="#2980b9", edgecolor="black", linewidth=0.5)
    ax1.bar(x + w/2, t_heap, w, label="R3 + Lazy Min-Heap", color="#16a085", edgecolor="black", linewidth=0.5)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=15, ha="right")
    ax1.set_ylabel("Runtime (giây, thang log)")
    ax1.set_title("Runtime thuần thuật toán MRC-MIN (exact_same_db = True)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    bars = ax2.bar(x, speedups, 0.55, color="#1abc9c", edgecolor="black", linewidth=0.5)
    for b, sp in zip(bars, speedups):
        ax2.text(b.get_x() + b.get_width() / 2, sp + 0.18, f"{sp:.2f}×", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax2.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1)
    ax2.set_ylim(0, max(speedups) + 1.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=15, ha="right")
    ax2.set_ylabel("Speedup (lần)")
    ax2.set_title("Speedup thuần từ cấu trúc dữ liệu lazy min-heap")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    _save_fig(fig, "fig5_lazy_heap_speedup")


def plot_fig6_incremental_speedup(v1_data, audit):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    ratios = [1, 5, 10]
    v1_inc = {(r["dataset"], int(round(r["delta_ratio"] * 100))): r["speedup_inc"] for r in v1_data["incremental"]}
    # Tính thêm speedup của incremental v2 static từ check5_10 so với T_full trong comparison_v1_vs_v2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for ds in datasets:
        ys = [v1_inc[(ds, r)] for r in ratios]
        ax1.plot(ratios, ys, marker="o", linewidth=2, label=ds)
    ax1.set_xticks(ratios)
    ax1.set_xticklabels(["1%", "5%", "10%"])
    ax1.set_xlabel("Tỷ lệ thay đổi dữ liệu ΔD")
    ax1.set_ylabel("Speedup (T_full / T_inc)")
    ax1.set_title("Inc-MRC v1 (Static): Speedup 8.7×–173.4×")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(ncol=2)

    # Đối chiếu static vs remine time (check5_10) ở ΔD=10%
    rows10 = [r for r in audit["check5_10_static_vs_remine_all6"] if int(round(r["ratio"] * 100)) == 10]
    x = np.arange(len(rows10))
    t_stat = [r["t_static"] for r in rows10]
    t_rem = [r["t_remine"] for r in rows10]
    w = 0.36
    ax2.bar(x - w/2, t_stat, w, label="Inc-MRC v2 (Static)", color="#27ae60", edgecolor="black", linewidth=0.5)
    ax2.bar(x + w/2, t_rem, w, label="Inc-MRC v2 (Khai phá lại — Apriori)", color="#e74c3c", edgecolor="black", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["dataset"] for r in rows10], rotation=15, ha="right")
    ax2.set_ylabel("Runtime (giây, thang log)")
    ax2.set_title("Trade-off Incremental tại ΔD=10%: static vs remine RIs")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    _save_fig(fig, "fig6_incremental_speedup")


def plot_fig7_and_8_grid_search():
    p_nd = os.path.join(RESULTS_DIR, "grid_search_RecordLink_near_delta.json")
    gd = json.load(open(p_nd, encoding="utf-8"))
    rows = gd["all_results"]
    v0 = gd["v0_baseline"]

    alphas = sorted({r["alpha"] for r in rows})
    lams = sorted({r["lam"] for r in rows})
    # Hình 7: Heatmap alpha x lam (lấy min MC trên beta, gamma tại từng cặp alpha, lam)
    mat = np.zeros((len(alphas), len(lams)))
    for i, a in enumerate(alphas):
        for j, l in enumerate(lams):
            sub = [r["MC"] for r in rows if r["alpha"] == a and r["lam"] == l]
            mat[i, j] = min(sub)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto")
    ax.set_xticks(np.arange(len(lams)))
    ax.set_xticklabels([str(l) for l in lams])
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_yticklabels([str(a) for a in alphas])
    ax.set_xlabel("λ (trọng số ưu tiên giữ S(i))")
    ax.set_ylabel("α (trọng số phạt N(i))")
    ax.set_title(f"Khảo sát 108 tổ hợp (RecordLink, vùng biên δ): Min MC theo (α, λ)\n(R0 baseline MC = {v0['MC']:.4f})")
    mid_val = (float(mat.min()) + float(mat.max())) / 2.0
    for i in range(len(alphas)):
        for j in range(len(lams)):
            ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center",
                    color="white" if mat[i, j] < mid_val else "black", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Min MC")
    plt.tight_layout()
    _save_fig(fig, "fig7_grid_search_heatmap")

    # Hình 8: Scatter MC vs AC trên 108 tổ hợp (tô màu theo ISS)
    mcs = [r["MC"] for r in rows]
    acs = [r["AC"] for r in rows]
    isss = [r["ISS"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    sc = ax.scatter(mcs, acs, c=isss, cmap="viridis", s=55, alpha=0.85, edgecolors="black", linewidths=0.4)
    ax.scatter([v0["MC"]], [v0["AC"]], color="#e74c3c", marker="*", s=240, zorder=5,
               label=f"R0 — Gốc chuẩn (MC={v0['MC']:.4f}, AC={v0['AC']:.4f}, ISS={v0['ISS']:.4f})")
    best = gd["top5"][0]
    ax.scatter([best["MC"]], [best["AC"]], color="#2ecc71", marker="D", s=110, edgecolors="black", zorder=6,
               label=f"DM-MRC v2 Tuned: MC={best['MC']:.4f}, AC={best['AC']:.4f}, ISS={best['ISS']:.4f}")
    ax.axvline(v0["MC"], color="#e74c3c", linestyle="--", alpha=0.5)
    ax.axhline(v0["AC"], color="#e74c3c", linestyle="--", alpha=0.5)
    ax.set_ylim(0.115, 0.338)
    ax.set_xlabel("Missing Cost (MC) ↓")
    ax.set_ylabel("Artificial Cost (AC) ↓")
    ax.set_title("Không gian đánh đổi (MC, AC, ISS) qua 108 tổ hợp trên RecordLink (vùng biên δ)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.colorbar(sc, ax=ax, label="ISS ↑")
    plt.tight_layout()
    _save_fig(fig, "fig8_pareto_mc_ac_iss")


def plot_fig9_out_of_sample(audit):
    rows = audit["check2_7_out_of_sample_weights"]
    labels = [r["case"] for r in rows]
    v0_mc = [r["V0"]["MC"] for r in rows]
    def_mc = [r["v2_default"]["MC"] for r in rows]
    tun_mc = [r["v2_tuned"]["MC"] for r in rows]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.5, 5))
    ax.bar(x - w, v0_mc, w, label="R0 — MRC-MIN (Gốc chuẩn)", color="#2980b9", edgecolor="black", linewidth=0.4)
    ax.bar(x, def_mc, w, label="DM-MRC v2 (Mặc định)", color="#f39c12", edgecolor="black", linewidth=0.4)
    ax.bar(x + w, tun_mc, w, label="DM-MRC v2 (Tuned)", color="#27ae60", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Missing Cost (MC) ↓")
    ax.set_title("Kiểm chứng Out-of-Sample bộ trọng số (0.5, 0.5, 0.5, 1.0) trên 11 tập SRI (RecordLink & Mushrooms)")
    ax.set_ylim(0, max(max(v0_mc), max(def_mc)) + 0.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    _save_fig(fig, "fig9_out_of_sample_11sets")


def plot_fig10_dm_incremental_ablation(audit):
    ratios = audit["check6_dm_incremental_ablation"]["ratios"]
    xs = [f"{int(r['ratio']*100)}%" for r in ratios]
    inc_mc = [r["Inc_MRC"]["MC"] for r in ratios]
    dmb_mc = [r["DM_base_Inc_delta"]["MC"] for r in ratios]
    dmi_mc = [r["DM_Incremental"]["MC"] for r in ratios]

    inc_ac = [r["Inc_MRC"]["AC"] for r in ratios]
    dmb_ac = [r["DM_base_Inc_delta"]["AC"] for r in ratios]
    dmi_ac = [r["DM_Incremental"]["AC"] for r in ratios]

    x = np.arange(len(xs))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, vals, title, ylab, ymax in [
        (ax1, (inc_mc, dmb_mc, dmi_mc), "RecordLink (nhân quả, Static): MC ↓", "Missing Cost (MC)", 0.59),
        (ax2, (inc_ac, dmb_ac, dmi_ac), "RecordLink (nhân quả, Static): AC ↓", "Artificial Cost (AC)", 0.35),
    ]:
        ax.bar(x - w, vals[0], w, label="Inc-MRC (MIN + MIN)", color="#2980b9", edgecolor="black", linewidth=0.4)
        ax.bar(x, vals[1], w, label="DM gốc + MIN mới", color="#f39c12", edgecolor="black", linewidth=0.4)
        ax.bar(x + w, vals[2], w, label="DM-Inc v2 (DM + DM)", color="#27ae60", edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(xs)
        ax.set_xlabel("Tỷ lệ thay đổi ΔD")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ymax)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    _save_fig(fig, "fig10_dm_incremental_ablation")


if __name__ == "__main__":
    comp = json.load(open(os.path.join(RESULTS_DIR, "comparison_v1_vs_v2.json"), encoding="utf-8"))
    audit = json.load(open(os.path.join(RESULTS_DIR, "audit_checks_v2.json"), encoding="utf-8"))
    v1_data = json.load(open(os.path.join(BASE_DIR, "results", "python_v1", "dm_incremental_results.json"), encoding="utf-8"))
    r0_iso = json.load(open(os.path.join(BASE_DIR, "data", "reconstructed_datasets", "r0_r1_r2_r3_isolation.json"), encoding="utf-8"))

    plot_fig3_runtime_5versions(comp, r0_iso)
    plot_fig4_quality_5versions(comp, r0_iso)
    plot_fig5_lazy_heap_speedup(audit)
    plot_fig6_incremental_speedup(v1_data, audit)
    plot_fig7_and_8_grid_search()
    plot_fig9_out_of_sample(audit)
    plot_fig10_dm_incremental_ablation(audit)
    print(f"Hoàn tất sinh 8 hình thật vào: {FIG_DIR}")
