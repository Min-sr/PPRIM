# `results_v2/` — Kết quả thực nghiệm thật của phiên bản v2

Mọi số liệu và hình ảnh trong thư mục này đều được sinh trực tiếp từ các script trong `DM_Incremental_MRC_v2/`:

- `dm_mrc_v2_Foodmart_Foodmart_ge2_Mushrooms_Retail_T10I4D100K.json` — Kết quả `DM-MRC v2`, `Foodmart_ge2`, `Incremental v2` & `DM-Incremental v2` trên 4 bộ nhẹ/trung bình.
- `dm_mrc_v2_RecordLink.json` — Kết quả trên `RecordLink` dùng bộ trọng số tuned `(0.5, 0.5, 0.5, 1.0)`.
- `dm_mrc_v2_Chainstore_Chainstore_ge2.json` — Kết quả trên `Chainstore` và `Chainstore_ge2`.
- `grid_search_RecordLink_rare_active.json` & `grid_search_RecordLink_near_delta.json` — Khảo sát 108 tổ hợp trọng số `(alpha, beta, gamma, lam)` × 2 chế độ trên `RecordLink`.
- `recordlink_incremental_analysis.json` — Phân tích chi tiết nguyên nhân biến động `MC` trên `RecordLink` tại `ΔD = 1%, 5%, 10%` (`static` vs `remine` & victim trace).
- `audit_checks_v2.json` — Bằng chứng chạy thật cho 10 điểm kiểm chứng phản biện (JSON consistency, lazy min-heap isolation `1.12×–9.74×`, Pareto tie-break audit, out-of-sample 11 tập SRI chưa thấy, causal ablation `RIs_base`, `static vs remine` trên 6 bộ, `ge2` decision diff).
- `comparison_v1_vs_v2.json` & `comparison_v1_vs_v2.md` — Bảng tổng hợp 5 phiên bản (`GitHub`, `523_baseline`, `523_optimized`, `v1`, `v2`) trên 6 bộ × 12 chỉ số.
- `figures/` — 8 biểu đồ (`.png` 300 dpi + `.pdf`) sinh bởi `plot_results.py`.
