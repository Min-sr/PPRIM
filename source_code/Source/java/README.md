# PPRIM — Java SE 25 Standalone Implementation

Dự án độc lập cài đặt các thuật toán **Privacy-Preserving Rare Itemset Mining (PPRIM)** trên **Java SE 25 thuần** (không dùng thư viện ngoài, không dùng Maven/Gradle), tuân thủ mô hình **server class (thuật toán) — client class (thí nghiệm)** và giao diện dòng lệnh (CLI).

Python **chỉ** được dùng ở thư mục `analysis/` để phân tích kết quả JSON và vẽ biểu đồ.

---

## 1. Cấu trúc thư mục

```text
PPRIM_JavaSE25/
├── src/                                  # Toàn bộ mã nguồn Java SE 25 (không thư viện ngoài)
│   ├── ItemsetKey.java                   # Server/model: khóa tập mục bất biến, chuẩn hóa thứ tự
│   ├── ItemsetUtils.java                 # Server/util: đọc/ghi tệp, kiểm tra dữ liệu, Rcount, Icount, F_border
│   ├── RareItemsetMiner.java             # Server: khai phá chính xác RI [m, n) bằng Eclat TID-array
│   ├── MetricsEvaluator.java             # Server: tính HF, MC, AC, ISS, DSS và thống kê chỉnh sửa
│   ├── JsonWriter.java                   # Server/util: xuất JSON thuần Java (zero dependency)
│   ├── DatasetConfig.java                # Cấu hình đường dẫn dữ liệu & tham số thực nghiệm
│   ├── MrcMinAlgorithm.java              # Server: thuật toán MRC-MIN (linear scan & Lazy Min-Heap)
│   ├── MrcMaxAlgorithm.java              # Server: thuật toán MRC-MAX (linear scan & Lazy Min-Heap)
│   ├── DmMrcAlgorithm.java               # Server: thuật toán DM-MRC v2 (F_border, Score & Pareto)
│   ├── IncrementalMrcAlgorithm.java      # Server: thuật toán Incremental MRC v2 (static/remine/hybrid)
│   ├── DmIncrementalMrcAlgorithm.java    # Server: thuật toán DM-Incremental MRC v2
│   ├── Table14VerificationClient.java    # Client (Thí nghiệm 1): kiểm chứng Bảng 1–4 & edge cases
│   ├── BenchmarkExperimentClient.java    # Client (Thí nghiệm 2): benchmark 6 bộ dữ liệu
│   ├── GridSearchExperimentClient.java   # Client (Thí nghiệm 3): grid search 108 tổ hợp trọng số
│   ├── SriVariantExperimentClient.java   # Client (Thí nghiệm 4): biến thể SRI dài >= 2
│   ├── IncrementalExperimentClient.java  # Client (Thí nghiệm 5): cập nhật gia tăng nhân quả RI_base
│   └── CliApplication.java               # Ứng dụng dòng lệnh (menu tương tác + subcommands)
├── data/
│   ├── input/                            # Dữ liệu đầu vào đóng băng (*_d.txt, *_r.txt, *_sr_*.txt)
│   └── output/                           # Tệp JSON kết quả, summary.md và biểu đồ figures/
├── analysis/
│   └── analyze_and_plot.py               # Code Python phân tích & vẽ hình từ JSON
├── report/
│   ├── report.pdf                        # Báo cáo đồ án
│   └── baibao.pdf                        # Bài báo gốc tham khảo (Chen et al., 2025)
└── README.md
```

---

## 2. Yêu cầu môi trường

- **JDK 25 (Java SE 25)** (`javac` và `java` trong `PATH`). Không cần thư viện `.jar` ngoài, không cần Maven/Gradle.
- **Python 3.10+** với `numpy` và `matplotlib` (chỉ để chạy `analysis/analyze_and_plot.py`).
- Có thể mở và chạy trực tiếp bằng **Visual Studio Code** hoặc **IntelliJ IDEA** (đặt `src/` làm *Sources Root*).

Kiểm tra nhanh phiên bản JDK:

```bash
java -version
javac -version
```

---

## 3. Biên dịch & tạo Javadoc

Đứng tại thư mục `PPRIM_JavaSE25/`:

### Windows (PowerShell)
```powershell
New-Item -ItemType Directory -Force bin | Out-Null
javac -encoding UTF-8 -d bin src\*.java
```

### Linux / macOS / Git Bash
```bash
mkdir -p bin
javac -encoding UTF-8 -d bin src/*.java
```

### Sinh tài liệu Javadoc (tùy chọn)
```bash
javadoc -encoding UTF-8 -charset UTF-8 -docencoding UTF-8 -private -d javadoc src/*.java
```

Sau lệnh trên, mở `javadoc/index.html` bằng trình duyệt để xem đầy đủ tài liệu `/** ... */` của mọi attribute và method.

---

## 4. Hướng dẫn chạy chương trình dòng lệnh (CLI)

### Cách 1: Menu tương tác
```bash
java -cp bin CliApplication
```
Chọn số từ `1` đến `6` theo menu:
- `1`: Thí nghiệm 1 — Kiểm chứng Bảng 1–4 (Chen et al., 2025) và các trường hợp biên.
- `2`: Thí nghiệm 2 — Benchmark `MRC-MIN` (linear vs Lazy Min-Heap), `MRC-MAX`, `DM-MRC v2`.
- `3`: Thí nghiệm 3 — Grid search 108 tổ hợp trọng số `(alpha, beta, gamma, lambda)`.
- `4`: Thí nghiệm 4 — So sánh trên các bộ `|sri| >= 2` (`Foodmart_ge2`, `Chainstore_ge2`).
- `5`: Thí nghiệm 5 — `Incremental MRC v2` và `DM-Incremental MRC v2` (nhân quả `RI_base`, `ΔD ∈ {1%, 5%, 10%}`).
- `6`: Chạy một thuật toán tùy chọn trên đường dẫn file đầu vào bất kỳ.

### Cách 2: Gọi trực tiếp từng subcommand
```bash
# Thí nghiệm 1: Kiểm chứng Bảng 1–4 & edge cases
java -cp bin CliApplication table14

# Thí nghiệm 2: Benchmark (mặc định cả 6 bộ; có thể lọc tên dataset)
java -cp bin CliApplication benchmark
java -cp bin CliApplication benchmark Foodmart Mushrooms RecordLink

# Thí nghiệm 3: Grid search 108 trọng số
java -cp bin CliApplication grid RecordLink near_delta
java -cp bin CliApplication grid RecordLink rare_active

# Thí nghiệm 4: Thực nghiệm SRI dài >= 2
java -cp bin CliApplication sri-ge2

# Thí nghiệm 5: Cập nhật gia tăng nhân quả (mặc định cả 6 bộ; có thể lọc tên)
java -cp bin CliApplication incremental
java -cp bin CliApplication incremental Foodmart Mushrooms Retail
```

### Cách 3: Chạy trực tiếp từng client class
```bash
java -cp bin Table14VerificationClient
java -cp bin BenchmarkExperimentClient Foodmart Mushrooms
java -cp bin GridSearchExperimentClient RecordLink near_delta
java -cp bin SriVariantExperimentClient
java -cp bin IncrementalExperimentClient Foodmart Mushrooms
```

> **Lưu ý hiệu năng:** Bộ `Chainstore` (~1,11 triệu giao dịch) và `RecordLink` tốn nhiều thời gian và bộ nhớ hơn các bộ nhỏ. Nên cấp thêm heap khi chạy full 6 bộ:
> ```bash
> java -Xmx4g -cp bin CliApplication benchmark
> ```

---

## 5. Phân tích & vẽ hình bằng Python

Sau khi chạy xong các client Java (dữ liệu JSON nằm trong `data/output/`), chạy:

```bash
pip install numpy matplotlib
python analysis/analyze_and_plot.py
```

Kết quả đầu ra:
- `data/output/summary.md`: bảng tổng hợp Markdown cho tất cả thí nghiệm đã chạy.
- `data/output/figures/`: các biểu đồ `.png` và `.pdf`:
  - `fig_benchmark_runtime.*` — so sánh runtime (log scale).
  - `fig_benchmark_quality.*` — so sánh `MC` và `AC`.
  - `fig_lazy_heap_speedup.*` — tăng tốc thuần của Lazy Min-Heap.
  - `fig_grid_search_<dataset>_<mode>.*` — trade-off `MC` vs `edit_count` và biên Pareto.
  - `fig_incremental_speedup.*` — mức tăng tốc cập nhật gia tăng `ΔD ∈ {1%, 5%, 10%}`.

---

## 6. Ghi chú đối chiếu kết quả
- Các chỉ số chất lượng (`HF = 0`, `MC`, `AC`, `ISS`, `DSS`, số mục xóa, số giao dịch sửa) là tất định và khớp với thuật toán gốc nhờ phá hòa theo `(Rcount, index)` và `(Icount, item)`.
- Thời gian thực thi (giây) và tỷ lệ tăng tốc được đo trực tiếp bằng `System.nanoTime()` trên JVM nên sẽ khác số đo Python trước đây.
