"""
analyze_and_plot.py — Phân tích & vẽ biểu đồ từ kết quả JSON của ứng dụng Java SE 25.

Hoàn toàn độc lập với mã nguồn Python cũ: chỉ đọc các tệp JSON xuất ra trong
``data/output/`` và sinh bảng tóm tắt Markdown cùng biểu đồ PNG/PDF trong
``data/output/figures/``.

Cách chạy (từ thư mục gốc ``PPRIM_JavaSE25/``):
    python analysis/analyze_and_plot.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_CODE_DIR = ROOT_DIR.parent.parent
OUTPUT_DIR = SOURCE_CODE_DIR / "results" / "java"
FIG_DIR = OUTPUT_DIR / "figures"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        print(f"[SKIP] Chưa có tệp kết quả: {path.relative_to(SOURCE_CODE_DIR)}")
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return str(val)


def summarize_benchmark(data: dict[str, Any], lines: list[str]) -> None:
    rows = data.get("results", [])
    if not rows:
        return

    lines.append("## 1. Benchmark MRC-MIN / MRC-MAX / DM-MRC v2\n")
    lines.append("| Dataset | Variant | Runtime (s) | HF | MC | AC | ISS | DSS | Edits | ModTx (%) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['variant']} | {_fmt(r.get('runtime'), 3)} | "
            f"{_fmt(r.get('HF'))} | {_fmt(r.get('MC'))} | {_fmt(r.get('AC'))} | "
            f"{_fmt(r.get('ISS'))} | {_fmt(r.get('DSS'))} | "
            f"{_fmt(r.get('edit_count'))} | {_fmt(r.get('modified_tx_pct'), 2)} |"
        )
    lines.append("")

    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    lookup = {(r["dataset"], r["variant"]): r for r in rows}

    # Biểu đồ 1: Thời gian thực thi (log-scale)
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(variants))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, var in enumerate(variants):
        vals = [max(lookup.get((ds, var), {}).get("runtime", 1e-6) or 1e-6, 1e-6) for ds in datasets]
        ax.bar(x + (i - len(variants) / 2 + 0.5) * width, vals, width=width, label=var)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15)
    ax.set_ylabel("Thời gian thực thi (s, log scale)")
    ax.set_title("Runtime so sánh các biến thể thuật toán (Java SE 25)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_benchmark_runtime.png", dpi=180)
    fig.savefig(FIG_DIR / "fig_benchmark_runtime.pdf")
    plt.close(fig)

    # Biểu đồ 2: Chất lượng MC và AC giữa các biến thể
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, metric, title in [
        (axes[0], "MC", "Missing Cost (MC) — thấp hơn tốt hơn"),
        (axes[1], "AC", "Artificial Cost (AC) — thấp hơn tốt hơn"),
    ]:
        for i, var in enumerate(variants):
            vals = [lookup.get((ds, var), {}).get(metric) or 0.0 for ds in datasets]
            ax.bar(x + (i - len(variants) / 2 + 0.5) * width, vals, width=width, label=var)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=15)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=7.5, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_benchmark_quality.png", dpi=180)
    fig.savefig(FIG_DIR / "fig_benchmark_quality.pdf")
    plt.close(fig)

    # Biểu đồ 3: Tăng tốc Lazy Min-Heap so với linear scan
    heap_speedups = []
    for ds in datasets:
        row = lookup.get((ds, "MRC-MIN_lazy_heap"), {})
        heap_speedups.append(row.get("speedup_vs_linear") or 1.0)
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    bars = ax.bar(datasets, heap_speedups, color="#2563eb", alpha=0.88)
    ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Baseline (1.0x)")
    for bar, val in zip(bars, heap_speedups):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}x", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Tốc độ (Linear / Lazy Min-Heap)")
    ax.set_title("Mức tăng tốc của Lazy Min-Heap trên MRC-MIN (Java SE 25)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_lazy_heap_speedup.png", dpi=180)
    fig.savefig(FIG_DIR / "fig_lazy_heap_speedup.pdf")
    plt.close(fig)


def summarize_grid_search(path: Path, lines: list[str]) -> None:
    data = _load_json(path)
    if not data:
        return
    all_rows = data.get("all_rows", [])
    pareto = data.get("pareto_frontier", [])
    base = data.get("baseline_v0", {})
    if not all_rows:
        return

    ds = data.get("dataset", "Dataset")
    fb = data.get("f_border_mode", "mode")
    lines.append(f"## 2. Grid Search 108 trọng số ({ds} — `{fb}`)\n")
    lines.append(
        f"- Baseline MRC-MIN: MC={_fmt(base.get('MC'))}, AC={_fmt(base.get('AC'))}, "
        f"ISS={_fmt(base.get('ISS'))}, DSS={_fmt(base.get('DSS'))}, edits={_fmt(base.get('edit_count'))}\n"
    )
    lines.append("| alpha | beta | gamma | lambda | MC | AC | ISS | DSS | Edits |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data.get("top5", []):
        lines.append(
            f"| {_fmt(r.get('alpha'), 1)} | {_fmt(r.get('beta'), 1)} | {_fmt(r.get('gamma'), 1)} | "
            f"{_fmt(r.get('lam'), 1)} | {_fmt(r.get('MC'))} | {_fmt(r.get('AC'))} | "
            f"{_fmt(r.get('ISS'))} | {_fmt(r.get('DSS'))} | {_fmt(r.get('edit_count'))} |"
        )
    lines.append("")

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    edits = [r["edit_count"] for r in all_rows]
    mcs = [r["MC"] if r["MC"] is not None else 0.0 for r in all_rows]
    ax.scatter(edits, mcs, alpha=0.55, s=36, color="#64748b", label="108 tổ hợp trọng số")

    p_sorted = sorted(pareto, key=lambda r: (r["edit_count"], r["MC"] or 0.0))
    ax.plot(
        [r["edit_count"] for r in p_sorted],
        [r["MC"] if r["MC"] is not None else 0.0 for r in p_sorted],
        "o-",
        color="#dc2626",
        linewidth=1.6,
        markersize=6,
        label="Pareto frontier",
    )
    if base.get("edit_count") is not None and base.get("MC") is not None:
        ax.scatter(
            [base["edit_count"]],
            [base["MC"]],
            marker="*",
            s=190,
            color="#2563eb",
            zorder=5,
            label="Baseline MRC-MIN",
        )
    ax.set_xlabel("Edit count (số mục xóa)")
    ax.set_ylabel("Missing Cost (MC)")
    ax.set_title(f"Trade-off MC vs Edit Count — {ds} ({fb})")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    safe_name = path.stem
    fig.savefig(FIG_DIR / f"fig_{safe_name}.png", dpi=180)
    fig.savefig(FIG_DIR / f"fig_{safe_name}.pdf")
    plt.close(fig)


def summarize_incremental(data: dict[str, Any], lines: list[str]) -> None:
    rows = data.get("rows", [])
    if not rows:
        return

    lines.append("## 3. Incremental MRC v2 & DM-Incremental MRC v2 (nhân quả `RI_base`)\n")
    lines.append("| Dataset | ΔD | Full MRC (s) | Inc static (s / x) | Inc hybrid (s / x, rem) | DM-Inc static (s / x) | DM-Inc hybrid (s / x, rem) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        inc_s = r["inc_static"]
        inc_h = r["inc_hybrid"]
        dm_s = r["dm_inc_static"]
        dm_h = r["dm_inc_hybrid"]
        lines.append(
            f"| {r['dataset']} | {int(r['delta_ratio'] * 100)}% | {_fmt(r['t_full_mrc'], 3)} | "
            f"{_fmt(inc_s['t'], 4)} / {_fmt(inc_s['speedup_vs_full_mrc'], 1)}x | "
            f"{_fmt(inc_h['t'], 4)} / {_fmt(inc_h['speedup_vs_full_mrc'], 1)}x ({inc_h['remined']}) | "
            f"{_fmt(dm_s['t'], 4)} / {_fmt(dm_s['speedup_vs_full_mrc'], 1)}x | "
            f"{_fmt(dm_h['t'], 4)} / {_fmt(dm_h['speedup_vs_full_mrc'], 1)}x ({dm_h['remined']}) |"
        )
    lines.append("")

    labels = [f"{r['dataset']}\nΔD={int(r['delta_ratio'] * 100)}%" for r in rows]
    x = np.arange(len(rows))
    width = 0.2
    fig, ax = plt.subplots(figsize=(max(10.0, len(rows) * 0.72), 5.0))
    for i, (key, title, color) in enumerate([
        ("inc_static", "Inc static", "#16a34a"),
        ("inc_hybrid", "Inc hybrid", "#2563eb"),
        ("dm_inc_static", "DM-Inc static", "#f59e0b"),
        ("dm_inc_hybrid", "DM-Inc hybrid", "#dc2626"),
    ]):
        vals = [max(r[key]["speedup_vs_full_mrc"], 1e-4) for r in rows]
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=title, color=color, alpha=0.88)
    ax.axhline(1.0, color="#111827", linestyle="--", linewidth=1.1, label="Full rerun (1.0x)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
    ax.set_ylabel("Tốc độ so với chạy lại từ đầu (log scale)")
    ax.set_title("Mức tăng tốc cập nhật gia tăng (Java SE 25, causal RI_base)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_incremental_speedup.png", dpi=180)
    fig.savefig(FIG_DIR / "fig_incremental_speedup.pdf")
    plt.close(fig)


def summarize_sri_ge2(data: dict[str, Any], lines: list[str]) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    lines.append("## 4. Thực nghiệm SRI dài >= 2 (`Foodmart_ge2`, `Chainstore_ge2`)\n")
    lines.append("| Dataset | Variant | Runtime (s) | HF | MC | AC | ISS | DSS | Edits |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['variant']} | {_fmt(r.get('runtime'), 3)} | "
            f"{_fmt(r.get('HF'))} | {_fmt(r.get('MC'))} | {_fmt(r.get('AC'))} | "
            f"{_fmt(r.get('ISS'))} | {_fmt(r.get('DSS'))} | {_fmt(r.get('edit_count'))} |"
        )
    lines.append("")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Tóm tắt kết quả thực nghiệm PPRIM (Java SE 25)",
        "",
        "Tệp này được tạo tự động bởi `analysis/analyze_and_plot.py` từ các tệp JSON trong `data/output/`.",
        "",
    ]

    found_any = False

    t14 = _load_json(OUTPUT_DIR / "table14_verification.json")
    if t14:
        found_any = True
        lines.append("## 0. Kiểm chứng Bảng 1–4 (Chen et al., 2025)\n")
        lines.append(f"- Trạng thái: `all_passed = {t14.get('all_passed')}`\n")
        lines.append("| Variant | Khớp Bảng 4 | HF | MC | AC | ISS | DSS | Edits |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in t14.get("results", []):
            lines.append(
                f"| {r['variant']} | {r.get('match_table4')} | {_fmt(r.get('HF'))} | "
                f"{_fmt(r.get('MC'))} | {_fmt(r.get('AC'))} | {_fmt(r.get('ISS'))} | "
                f"{_fmt(r.get('DSS'))} | {_fmt(r.get('edit_count'))} |"
            )
        lines.append("")

    bench = _load_json(OUTPUT_DIR / "benchmark_results.json")
    if bench:
        found_any = True
        summarize_benchmark(bench, lines)

    for grid_path in sorted(OUTPUT_DIR.glob("grid_search_*.json")):
        found_any = True
        summarize_grid_search(grid_path, lines)

    sri_ge2 = _load_json(OUTPUT_DIR / "sri_ge2_results.json")
    if sri_ge2:
        found_any = True
        summarize_sri_ge2(sri_ge2, lines)

    inc = _load_json(OUTPUT_DIR / "incremental_causal_results.json")
    if inc:
        found_any = True
        summarize_incremental(inc, lines)

    if not found_any:
        print("Không tìm thấy tệp JSON nào trong data/output/. Hãy chạy các experiment client Java trước.")
        return

    summary_path = OUTPUT_DIR / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã tạo bảng tóm tắt: {summary_path.relative_to(SOURCE_CODE_DIR)}")
    print(f"Đã lưu biểu đồ tại : {FIG_DIR.relative_to(SOURCE_CODE_DIR)}")


if __name__ == "__main__":
    main()
