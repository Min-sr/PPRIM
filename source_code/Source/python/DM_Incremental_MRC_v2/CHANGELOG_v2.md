# CHANGELOG v2 (so với v1 trong `DM_Incremental_MRC/`)

`DM_Incremental_MRC/` (v1) được giữ nguyên đóng băng làm phiên bản trước cải tiến.
`DM_Incremental_MRC_v2/` (v2) là bản độc lập triển khai 5 cải tiến sau:

## Các cải tiến chính
1. **`F(i)` → `F_border(i)` (`mrc_core_v2.py`, `dm_mrc_v2.py`)**:
   - Sửa lỗi thiết kế của v1 (đo frequent itemsets với `minsup = n` nằm ngoài miền hiếm).
   - `F_border(i)` đo số tập mục thuộc miền hiếm `[m, n)` đang còn hiệu lực (`sup >= delta`) chứa item `i` (hỗ trợ chế độ `rare_active`, `rare_active_all`, và `near_delta` sát ngưỡng `delta`).
2. **Grid search trọng số `(alpha, beta, gamma, lam)` (`grid_search_weights.py`)**:
   - Khảo sát đầy đủ `4 × 3 × 3 × 3 = 108` tổ hợp trọng số trên `RecordLink`, trích xuất Pareto frontier (`MC` vs `edit_count`).
3. **Thử nghiệm trên tập SRI dài ≥ 2 (`build_sri_variants.py`, `run_experiments_v2.py`)**:
   - Bổ sung `Foodmart_ge2` (`[0.0005, 0.0015)`) và `Chainstore_ge2` (`[0.001, 0.003)`) với các tập SRI có `|sri| ≥ 2` để 4 tiêu chí của DM-MRC có không gian lựa chọn thực sự.
4. **Phân tích nguyên nhân biến động MC ở `RecordLink` `ΔD = 10%` (`analyze_incremental_recordlink.py`)**:
   - So sánh `ri_strategy='static'` vs `'remine'`, đếm số RIs thêm/bớt khi database tăng từ 90% lên 100%, và ghi vết giao dịch victim trên `D_base` vs `ΔD`.
5. **Đóng góp dữ liệu `sri_variants` (D contribution) (`build_sri_variants.py`)**:
   - Sinh bộ biến thể SRI đa dạng vào `reconstructed_datasets/sri_variants/` theo `|SRI| ∈ {10, 25, 50, 100}`, độ dài `|sri| ∈ {1, 2, 3}` và `seed0..seed4`.
6. **Tổng hợp đối chiếu tự động (`analysis_v1_vs_v2.py`)**:
   - Gộp kết quả thực nghiệm thực tế của cả 5 phiên bản: `GitHub (MY_MIN/MAX)`, `523_baseline`, `523_optimized`, `v1`, và `v2`.
