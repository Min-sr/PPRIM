"""
Sinh sạch toàn bộ 7 hình minh họa cho báo cáo ĐATN (PNG 300 dpi + PDF).
Dùng hoàn toàn nhãn tiếng Việt học thuật thống nhất, không chứa ký hiệu nội bộ.
Nguồn dữ liệu: các tệp JSON thực nghiệm trong reconstructed_datasets/ và results_v2/.
Lưu đầu ra vào: DM_Incremental_MRC_v2/results_v2/figures_thesis/ và sao chép sang DATN1/image/.
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_V2 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(BASE_V2)))
RESULTS_DIR = os.path.join(ROOT, "results", "python_v2")
OUT_DIR = os.path.join(RESULTS_DIR, "figures_thesis")
LATEX_IMG_DIR = os.path.join(RESULTS_DIR, "figures_thesis")
os.makedirs(OUT_DIR, exist_ok=True)

# Bảng màu học thuật nhất quán
C_BASE = "#345980"      # Tái lập / MRC-MIN chuẩn
C_TIE = "#d9822b"       # Phá hòa / nhánh phụ
C_OPT = "#2b80b5"       # Tối ưu cấu trúc
C_SUM = "#1e3a5f"       # Tổng hợp
C_HEAP = "#1d8a7a"      # Lazy Min-Heap / DM-MRC cận biên / Tĩnh
C_V1 = "#8e5ea2"        # DM-MRC (bản đầu)
C_RED = "#c04d3c"       # Nhấn mạnh / chậm hơn
C_DARK = "#1f2d3d"
C_GRID = "#cbd5e1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "legend.fontsize": 8.6,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _save_and_copy(fig, stem):
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)
    shutil.copy2(png_path, os.path.join(LATEX_IMG_DIR, f"{stem}.png"))
    print(f"Saved & copied: {stem}.png")


def _clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.55, color=C_GRID, linewidth=0.7)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# HÌNH 3.1: Luồng xử lý tổng quát của bài toán PPRIM (Bước 2: Eclat)
# ---------------------------------------------------------------------------
def plot_pprim_workflow():
    fig, ax = plt.subplots(figsize=(14.5, 4.9))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.text(
        7.25, 4.48, "LUỒNG XỬ LÝ TỔNG QUÁT CỦA BÀI TOÁN PPRIM",
        ha="center", va="center", fontsize=14, fontweight="bold", color=C_DARK,
    )

    def draw_box(x, y, w, h, title, body, fc, ec, title_c):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                fontsize=8.9, color="#1e293b", linespacing=1.35)

    def draw_arrow(p1, p2, color="#334155", ls="-", lw=1.7):
        arr = FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=13,
            color=color, linewidth=lw, linestyle=ls,
            shrinkA=2, shrinkB=2,
        )
        ax.add_patch(arr)

    # Hàng trên (5 bước)
    y_top, h_top, w_top, gap = 2.45, 1.48, 2.52, 0.33
    xs = [0.28 + i * (w_top + gap) for i in range(5)]

    draw_box(
        xs[0], y_top, w_top, h_top,
        "1. CSDL gốc D",
        "Giao dịch nhị phân\nNgưỡng [m, n)\nδ = |D| · m",
        "#f1f5f9", "#345980", "#1e3a5f",
    )
    draw_box(
        xs[1], y_top, w_top, h_top,
        "2. Khai phá RI",
        "Tập mục hiếm\nm ≤ freq(X, D) < n\n(Eclat — giao TID-set)",
        "#eef6fb", "#2b80b5", "#1b4f72",
    )
    draw_box(
        xs[2], y_top, w_top, h_top,
        "3. Phân tách",
        "SRI ⊆ RI (cần ẩn)\nNSRI = RI \\ SRI\n(cần bảo toàn)",
        "#fdf8ea", "#b78b1e", "#7a5b0c",
    )
    draw_box(
        xs[3], y_top, w_top, h_top,
        "4. Làm sạch dữ liệu",
        "Chọn giao dịch (Rcount)\nChọn mục xóa (Icount\nhoặc DM-MRC đa tiêu chí)",
        "#edf7f5", "#1d8a7a", "#115e53",
    )
    draw_box(
        xs[4], y_top, w_top, h_top,
        "5. CSDL đã ẩn D'",
        "Mọi SRI thỏa\nsup(SRI, D') < δ\n(mục tiêu HF = 0)",
        "#eaf7ef", "#278652", "#145a32",
    )

    for i in range(4):
        draw_arrow((xs[i] + w_top + 0.05, y_top + h_top / 2),
                   (xs[i + 1] - 0.05, y_top + h_top / 2))

    # Hàng dưới (2 bước)
    y_bot, h_bot = 0.42, 1.28
    draw_box(
        xs[1], y_bot, w_top + 1.35, h_bot,
        "6. Khai phá lại RI'",
        "Khai phá trên D' bằng Eclat cùng ngưỡng [m, n)\n→ xác định SRI' và NSRI'",
        "#f6f0fa", "#7d4ea0", "#4a235a",
    )
    draw_box(
        xs[2] + 1.95, y_bot, 6.20, h_bot,
        "7. Đánh giá chất lượng & hiệu năng",
        "Che giấu: HF, số SRI chưa ẩn   •   Bảo toàn: MC, số NSRI bị mất\n"
        "Tác động phụ: AC, số tập hiếm nhân tạo   •   Tương đồng: ISS, DSS\n"
        "Chi phí chỉnh sửa: số mục xóa, số giao dịch bị sửa (%)   •   Thời gian chạy (s)",
        "#f6f0fa", "#7d4ea0", "#4a235a",
    )

    # Mũi tên đối chiếu từ Bước 2 xuống Bước 6
    draw_arrow((xs[1] + 0.95, y_top - 0.06), (xs[1] + 0.95, y_bot + h_bot + 0.06),
               color="#64748b", ls="--", lw=1.5)
    ax.text(xs[1] + 0.78, (y_top + y_bot + h_bot) / 2, "đối chiếu\nRI gốc",
            ha="right", va="center", fontsize=8.3, color="#475569")

    # Mũi tên gấp khúc từ Bước 5 xuống Bước 6
    x_d5 = xs[4] + w_top / 2
    y_mid = 2.04
    x_d6 = xs[1] + (w_top + 1.35) / 2 + 0.35
    ax.plot([x_d5, x_d5, x_d6], [y_top - 0.06, y_mid, y_mid], color="#6c3483", linewidth=1.7)
    draw_arrow((x_d6, y_mid), (x_d6, y_bot + h_bot + 0.06), color="#6c3483", lw=1.7)

    # Mũi tên Bước 6 -> Bước 7
    draw_arrow((xs[1] + w_top + 1.35 + 0.06, y_bot + h_bot / 2),
               (xs[2] + 1.95 - 0.06, y_bot + h_bot / 2), color="#6c3483", lw=1.7)

    _save_and_copy(fig, "hinh3_1_luong_pprim")


# ---------------------------------------------------------------------------
# HÌNH 5.1: Ma trận cô lập 4 phiên bản & tần suất hòa Rcount
# ---------------------------------------------------------------------------
def plot_isolation_matrix(r0_iso):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    rows = {r["dataset"]: r for r in r0_iso["datasets_6_matrix"] if r["algo"] == "MRC-MIN"}

    t_tl = [rows[ds]["R0"]["runtime"] for ds in datasets]
    t_ph = [rows[ds]["R1"]["runtime"] for ds in datasets]
    t_ct = [rows[ds]["R2"]["runtime"] for ds in datasets]
    t_th = [rows[ds]["R3"]["runtime"] for ds in datasets]
    sp_ct = [a / b for a, b in zip(t_tl, t_ct)]

    tie_pcts = [rows[ds]["ties"]["tx_tie_pct"] for ds in datasets]
    tie_num = [rows[ds]["ties"]["tx_tie_steps"] for ds in datasets]
    tie_den = [rows[ds]["ties"]["total_steps"] for ds in datasets]

    x = np.arange(len(datasets))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    fig.subplots_adjust(wspace=0.22, top=0.80)

    ax1.bar(x - 1.5 * w, t_tl, w, label="Tái lập", color="#7f8c9a", edgecolor="#1f2937", linewidth=0.45)
    ax1.bar(x - 0.5 * w, t_ph, w, label="Phá hòa", color=C_TIE, edgecolor="#1f2937", linewidth=0.45)
    bars_ct = ax1.bar(x + 0.5 * w, t_ct, w, label="Tối ưu cấu trúc", color=C_OPT, edgecolor="#1f2937", linewidth=0.45)
    ax1.bar(x + 1.5 * w, t_th, w, label="Tổng hợp", color=C_SUM, edgecolor="#1f2937", linewidth=0.45)

    for b, sp in zip(bars_ct, sp_ct):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18,
                 f"{sp:.2f}×".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.5, rotation=90, color="#1b4f72", fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 280)
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=18, ha="right")
    ax1.set_ylabel("Thời gian chạy (giây, thang log)")
    ax1.set_title("(a) Thời gian chạy MRC-MIN bốn phiên bản\n(nhãn: mức tăng tốc Tối ưu cấu trúc so với Tái lập)", fontsize=10.5)
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax1)

    bars_tie = ax2.bar(x, tie_pcts, 0.54, color=C_RED, edgecolor="#1f2937", linewidth=0.5, alpha=0.88)
    for b, pct, n, d in zip(bars_tie, tie_pcts, tie_num, tie_den):
        n_s = f"{n:,}".replace(",", ".")
        d_s = f"{d:,}".replace(",", ".")
        p_s = f"{pct:.1f}%".replace(".", ",")
        ax2.text(b.get_x() + b.get_width() / 2, pct + 2.0,
                 f"{n_s}/{d_s}\n({p_s})", ha="center", va="bottom", fontsize=7.6, color="#1e293b")

    ax2.set_ylim(0, 118)
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=18, ha="right")
    ax2.set_ylabel("Tỷ lệ bước xảy ra hòa Rcount (%)")
    ax2.set_title("(b) Tần suất hòa Rcount khi chọn giao dịch\n(lý do cần phá hòa tất định)", fontsize=10.3)
    _clean_axes(ax2)

    fig.suptitle("Cô lập tác động phá hòa tất định và tối ưu cấu trúc dữ liệu trên sáu bộ dữ liệu",
                 fontsize=12.2, fontweight="bold", color=C_DARK, y=0.96)
    _save_and_copy(fig, "hinh5_1_co_lap_4_phien_ban")


# ---------------------------------------------------------------------------
# HÌNH 5.2: Mức tăng tốc thuần của Lazy Min-Heap
# ---------------------------------------------------------------------------
def plot_lazy_heap_speedup(audit):
    rows = audit["check3_lazy_heap_isolation"]
    datasets = [r["dataset"] for r in rows]
    speedups = [r["speedup_lazy_heap_vs_523opt"] for r in rows]
    t_opt = [r["t_523_opt"] for r in rows]
    t_heap = [r["t_lazy_heap_mrc_min"] for r in rows]

    x = np.arange(len(datasets))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.subplots_adjust(wspace=0.22)

    w = 0.36
    ax1.bar(x - w / 2, t_opt, w, label="Tổng hợp", color=C_OPT, edgecolor="#1f2937", linewidth=0.45)
    ax1.bar(x + w / 2, t_heap, w, label="Tổng hợp + Lazy Min-Heap", color=C_HEAP, edgecolor="#1f2937", linewidth=0.45)
    ax1.set_yscale("log")
    ax1.set_ylim(0.1, 150)
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=16, ha="right")
    ax1.set_ylabel("Thời gian chạy (giây, thang log)")
    ax1.set_title("(a) Thời gian chạy thuần thuật toán MRC-MIN\n(đầu ra trùng khớp 100% trên cả 6 bộ)", fontsize=10.3)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax1)

    bars = ax2.bar(x, speedups, 0.54, color="#26a69a", edgecolor="#1f2937", linewidth=0.45)
    for b, sp in zip(bars, speedups):
        ax2.text(b.get_x() + b.get_width() / 2, sp + 0.22,
                 f"{sp:.2f}×".replace(".", ","), ha="center", va="bottom",
                 fontweight="bold", fontsize=8.8, color=C_DARK)
    ax2.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.1, label="Ngưỡng không đổi (1,0×)")
    ax2.set_ylim(0, max(speedups) + 1.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=16, ha="right")
    ax2.set_ylabel("Mức tăng tốc (lần)")
    ax2.set_title("(b) Mức tăng tốc thuần từ hàng đợi ưu tiên lười\n(Lazy Min-Heap)", fontsize=10.3)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax2)

    _save_and_copy(fig, "hinh5_2_tang_toc_lazy_heap")


# ---------------------------------------------------------------------------
# HÌNH 5.3: So sánh chất lượng MC, AC, ISS (dùng kết quả live Retail 0,9150)
# ---------------------------------------------------------------------------
def plot_quality_comparison(comp, r0_iso, causal_data):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    r0_m = {r["dataset"]: r["R0"] for r in r0_iso["datasets_6_matrix"] if r["algo"] == "MRC-MIN"}
    lookup = {(r["dataset"], r["version"]): r for r in comp["table1_5versions"]}
    live_dm = {r["dataset"]: r["met_full_dm"] for r in causal_data["rows"] if round(r["delta_ratio"], 2) == 0.01}

    def get_dm_final(ds, mk):
        return live_dm[ds][mk]

    ver_list = [
        ("MRC-MIN (Tái lập)", C_BASE, "", lambda ds, mk: r0_m[ds][mk]),
        ("DM-MRC (bản đầu)", C_V1, "//", lambda ds, mk: lookup[(ds, "v1 DM-MRC-Score")][mk]),
        ("DM-MRC (cận biên; 0,5; 0,5; 0,5; 1,0)", C_HEAP, "", get_dm_final),
    ]
    metrics = [
        ("MC", "(a) Missing Cost (MC) ↓"),
        ("AC", "(b) Artificial Cost (AC) ↓"),
        ("ISS", "(c) Itemset Support Similarity (ISS) ↑"),
    ]
    x = np.arange(len(datasets))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))
    fig.subplots_adjust(wspace=0.20, top=0.79)

    for ax, (mkey, mtitle) in zip(axes, metrics):
        for i, (vlabel, col, hatch, getter) in enumerate(ver_list):
            vals = [getter(ds, mkey) for ds in datasets]
            ax.bar(x + (i - 1) * w, vals, w, label=vlabel, color=col,
                   hatch=hatch, edgecolor="#1f2937", linewidth=0.45)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=22, ha="right", fontsize=10.2)
        ax.tick_params(axis="y", labelsize=10.2)
        ax.set_title(mtitle, fontsize=11.8, pad=8)
        ax.set_ylim(0, 1.12)
        _clean_axes(ax)

        # Ghi số 0 cho các cột rỗng để người đọc thấy rõ
        if mkey in ("MC", "AC"):
            for idx, ds in enumerate(datasets):
                if max(getter(ds, mkey) for _, _, _, getter in ver_list) == 0.0:
                    ax.text(idx, 0.02, "0", ha="center", va="bottom", fontsize=9.2, color="#334155")

    axes[0].set_ylabel("Giá trị chỉ số", fontsize=11.2)
    # Chú thích điểm nổi bật trên RecordLink
    rl_v1_mc = lookup[("RecordLink", "v1 DM-MRC-Score")]["MC"]
    axes[0].annotate(
        f"{rl_v1_mc:.4f}\n(tăng so với tái lập)".replace(".", ","),
        xy=(4, rl_v1_mc + 0.01), xytext=(2.85, 0.78),
        ha="center", fontsize=9.4, color="#4a235a",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_V1, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_V1, lw=1.3),
    )

    rl_base_ac = r0_m["RecordLink"]["AC"]
    rl_fin_ac = get_dm_final("RecordLink", "AC")
    pct_drop = (rl_fin_ac - rl_base_ac) / rl_base_ac * 100.0
    axes[1].annotate(
        f"{rl_fin_ac:.4f}\n({pct_drop:.1f}% so với tái lập)".replace(".", ","),
        xy=(4 + w, rl_fin_ac + 0.01), xytext=(3.15, 0.56),
        ha="center", fontsize=9.4, color="#115e53",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_HEAP, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_HEAP, lw=1.3),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True,
               edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.99), fontsize=10.8)
    _save_and_copy(fig, "hinh5_3_so_sanh_chat_luong")


# ---------------------------------------------------------------------------
# HÌNH 5.4: Không gian đánh đổi (MC, AC, ISS) của hàm Score trên RecordLink
# ---------------------------------------------------------------------------
def plot_tradeoff_space():
    p_nd = os.path.join(RESULTS_DIR, "grid_search_RecordLink_near_delta.json")
    gd = json.load(open(p_nd, encoding="utf-8"))
    rows = gd["all_results"]
    v0 = gd["v0_baseline"]
    best = gd["top5"][0]

    mcs = [r["MC"] for r in rows]
    acs = [r["AC"] for r in rows]
    isss = [r["ISS"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    sc = ax.scatter(mcs, acs, c=isss, cmap="viridis", s=58, alpha=0.88,
                    edgecolors="#1f2937", linewidths=0.4)
    ax.scatter([v0["MC"]], [v0["AC"]], color=C_RED, marker="*", s=260, zorder=5,
               edgecolors="#1f2937", linewidths=0.5,
               label=f"MRC-MIN chuẩn (MC={v0['MC']:.4f}; AC={v0['AC']:.4f}; ISS={v0['ISS']:.4f})".replace(".", ","))
    ax.scatter([best["MC"]], [best["AC"]], color=C_HEAP, marker="D", s=125, zorder=6,
               edgecolors="#1f2937", linewidths=0.6,
               label=f"DM-MRC chọn (MC={best['MC']:.4f}; AC={best['AC']:.4f}; ISS={best['ISS']:.4f})".replace(".", ","))

    ax.axvline(v0["MC"], color=C_RED, linestyle="--", alpha=0.5, linewidth=1.0)
    ax.axhline(v0["AC"], color=C_RED, linestyle="--", alpha=0.5, linewidth=1.0)

    # Tô vùng cải thiện đồng thời MC & AC
    ax.axvspan(0.421, v0["MC"], ymin=0, ymax=(v0["AC"] - 0.115) / (0.338 - 0.115),
               color="#1d8a7a", alpha=0.06, zorder=0)
    ax.text(0.431, 0.236, "Vùng cải thiện\nđồng thời\nMC & AC", fontsize=7.6,
            color="#115e53", ha="center", va="center")
    ax.annotate("Cấu hình chọn\n(0,5; 0,5; 0,5; 1,0)",
                xy=(best["MC"], best["AC"]), xytext=(0.436, 0.195),
                ha="center", fontsize=8.0, color="#115e53",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_HEAP, linewidth=0.8),
                arrowprops=dict(arrowstyle="->", color=C_HEAP, lw=1.0))

    ax.set_xlim(0.421, 0.504)
    ax.set_ylim(0.115, 0.338)
    ax.set_xlabel("Chi phí mất mát (MC) ↓")
    ax.set_ylabel("Chi phí nhân tạo (AC) ↓")
    ax.set_title("Không gian đánh đổi (MC, AC, ISS) trên RecordLink (chế độ cận biên)", fontsize=11.0)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax, grid_axis="both")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("ISS ↑")
    _save_and_copy(fig, "hinh5_4_danh_doi_trong_so")


# ---------------------------------------------------------------------------
# HÌNH 5.5: Kiểm chứng ngoài mẫu chỉ số MC trên 11 cấu hình SRI
# ---------------------------------------------------------------------------
CASE_LABEL_MAP = {
    "RL_k10_seed0": "RecordLink – Mẫu 1",
    "RL_k10_seed1": "RecordLink – Mẫu 2",
    "RL_k10_seed2": "RecordLink – Mẫu 3",
    "RL_k10_seed3": "RecordLink – Mẫu 4",
    "RL_k10_seed4": "RecordLink – Mẫu 5",
    "RL_k25_seed0": "RecordLink – Mẫu 6",
    "RL_lenge2_k10_seed0": "RecordLink – Đa phần tử",
    "RL_len3_k10_seed0": "RecordLink – Dài 3",
    "Mush_k10_seed1": "Mushrooms – Mẫu 2",
    "Mush_k10_seed2": "Mushrooms – Mẫu 3",
    "Mush_len2_k10_seed0": "Mushrooms – Dài 2",
}


def plot_out_of_sample(audit):
    rows = audit["check2_7_out_of_sample_weights"]
    labels = [CASE_LABEL_MAP.get(r["case"], r["case"]) for r in rows]
    v0_mc = [r["V0"]["MC"] for r in rows]
    def_mc = [r["v2_default"]["MC"] for r in rows]
    tun_mc = [r["v2_tuned"]["MC"] for r in rows]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.8, 5.2))
    ax.bar(x - w, v0_mc, w, label="MRC-MIN (Tái lập)", color=C_BASE, edgecolor="#1f2937", linewidth=0.45)
    ax.bar(x, def_mc, w, label="DM-MRC (NSRI hoạt động; trọng số đều)", color=C_TIE, edgecolor="#1f2937", linewidth=0.45)
    ax.bar(x + w, tun_mc, w, label="DM-MRC (cận biên; bộ trọng số chọn)", color=C_HEAP, edgecolor="#1f2937", linewidth=0.45)

    ax.axvline(0.5, color="#475569", linestyle="--", linewidth=1.1)
    ymax = max(max(v0_mc), max(def_mc)) + 0.14
    ax.set_ylim(0, ymax)
    ax.text(0.0, ymax - 0.055, "Tham\nchiếu", ha="center", va="top", fontsize=8.4, color="#334155", fontweight="bold")
    ax.text(5.5, ymax - 0.035, "10 cấu hình kiểm chứng ngoài mẫu",
            ha="center", va="top", fontsize=9.5, color="#115e53", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=9.2)
    ax.tick_params(axis="y", labelsize=9.6)
    ax.set_ylabel("Chi phí mất mát (MC) ↓", fontsize=10.6)
    ax.set_title("Kiểm chứng ngoài mẫu trên các cấu hình SRI", fontsize=12.0, pad=28)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.075), frameon=True, edgecolor="#cbd5e1", fontsize=9.2)
    _clean_axes(ax)
    _save_and_copy(fig, "hinh5_5_kiem_chung_ngoai_mau")


# ---------------------------------------------------------------------------
# HÌNH 5.6: Mức tăng tốc cập nhật gia tăng nhân quả
# ---------------------------------------------------------------------------
def plot_causal_incremental(causal_data):
    datasets = ["Foodmart", "Mushrooms", "Retail", "T10I4D100K", "RecordLink", "Chainstore"]
    by_key = {(r["dataset"], round(r["delta_ratio"], 2)): r for r in causal_data["rows"]}

    inc_s_1 = [by_key[(ds, 0.01)]["inc_static"]["speedup_vs_r3"] for ds in datasets]
    dm_s_1 = [by_key[(ds, 0.01)]["dm_inc_static"]["speedup_vs_r3"] for ds in datasets]

    dm_h_1 = [by_key[(ds, 0.01)]["dm_inc_hybrid"]["speedup_vs_r3"] for ds in datasets]
    dm_h_5 = [by_key[(ds, 0.05)]["dm_inc_hybrid"]["speedup_vs_r3"] for ds in datasets]
    dm_h_10 = [by_key[(ds, 0.10)]["dm_inc_hybrid"]["speedup_vs_r3"] for ds in datasets]

    x = np.arange(len(datasets))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    fig.subplots_adjust(wspace=0.22)

    w = 0.36
    b1 = ax1.bar(x - w / 2, inc_s_1, w, label="Incremental MRC (tĩnh)", color=C_BASE, edgecolor="#1f2937", linewidth=0.45)
    b2 = ax1.bar(x + w / 2, dm_s_1, w, label="DM-Incremental MRC (tĩnh)", color=C_HEAP, edgecolor="#1f2937", linewidth=0.45)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5,
                 f"{v:.1f}×".replace(".", ","), ha="center", va="bottom",
                 fontsize=7.6, rotation=90, color=C_DARK)

    ax1.set_ylim(0, 162)
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=18, ha="right")
    ax1.set_ylabel("Mức tăng tốc so với chạy lại Tổng hợp (lần)")
    ax1.set_title("(a) Chiến lược tĩnh khi thêm ΔD = 1%\n(khởi tạo nhân quả từ dữ liệu cơ sở)", fontsize=10.3)
    ax1.legend(loc="upper right", frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax1)

    w3 = 0.25
    ax2.bar(x - w3, dm_h_1, w3, label="ΔD = 1% (không khai phá lại)", color=C_HEAP, edgecolor="#1f2937", linewidth=0.45)
    ax2.bar(x, dm_h_5, w3, label="ΔD = 5% (khai phá lại — Eclat)", color=C_TIE, edgecolor="#1f2937", linewidth=0.45)
    ax2.bar(x + w3, dm_h_10, w3, label="ΔD = 10% (khai phá lại — Eclat)", color=C_RED, edgecolor="#1f2937", linewidth=0.45)
    ax2.axhline(1.0, color="#1f2937", linestyle="--", linewidth=1.2, label="Ngưỡng hòa vốn (1,0×)")
    ax2.axhspan(0.1, 1.0, color=C_RED, alpha=0.06, zorder=0)

    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 450)
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=18, ha="right")
    ax2.set_ylabel("Mức tăng tốc so với chạy lại Tổng hợp (lần, thang log)")
    ax2.set_title("(b) DM-Incremental MRC — chiến lược lai\n(ngưỡng chuyển khai phá lại: 5%)", fontsize=10.3)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, edgecolor="#cbd5e1")
    _clean_axes(ax2)

    _save_and_copy(fig, "hinh5_6_cap_nhat_gia_tang")


if __name__ == "__main__":
    r0_iso = json.load(open(os.path.join(ROOT, "data", "reconstructed_datasets", "r0_r1_r2_r3_isolation.json"), encoding="utf-8"))
    comp = json.load(open(os.path.join(RESULTS_DIR, "comparison_v1_vs_v2.json"), encoding="utf-8"))
    audit = json.load(open(os.path.join(RESULTS_DIR, "audit_checks_v2.json"), encoding="utf-8"))
    causal = json.load(open(os.path.join(RESULTS_DIR, "dm_inc_causal_all6.json"), encoding="utf-8"))

    print("Using live met_full_dm from dm_inc_causal_all6.json (generated 2026-12-24 after final dm_mrc_v2.py edit)")

    plot_pprim_workflow()
    plot_isolation_matrix(r0_iso)
    plot_lazy_heap_speedup(audit)
    plot_quality_comparison(comp, r0_iso, causal)
    plot_tradeoff_space()
    plot_out_of_sample(audit)
    plot_causal_incremental(causal)
    print("Hoàn tất sinh 7 hình báo cáo vào:", OUT_DIR, "và", LATEX_IMG_DIR)
