================================================================================
ĐỒ ÁN TỐT NGHIỆP (DATN)
Đề tài: Privacy-Preserving Rare Itemset Mining (PPRIM)
        MRC-MIN / MRC-MAX, DM-MRC v2 & Incremental MRC v2
Sinh viên thực hiện: 52300043 - 52300134
Cơ sở tham khảo: Chen et al., Information Sciences (2025)
================================================================================

1. CẤU TRÚC THƯ MỤC NỘP BÀI
--------------------------------------------------------------------------------
52300043_52300134/
├── docs/                                 # Tài liệu báo cáo & tham khảo (không trùng lặp)
│   ├── 52300043_52300134.pdf             # Báo cáo đồ án tốt nghiệp
│   ├── baibao.pdf                        # Bài báo gốc Chen et al. (2025)
│   ├── GIAO_TRINH_CHAY_TAY_PPRIM_D_MAIN_v5.pdf
│   └── HUONG_DAN_CHAY_TAY_THUAT_TOAN.md  # Hướng dẫn chạy tay thuật toán
│
└── source_code/
    ├── Source/                           # Toàn bộ mã nguồn sạch (đã loại bỏ bin, __pycache__, .git, *.pyc)
    │   ├── python/                       # Mã nguồn Python của đồ án
    │   │   ├── MRC/                      # Tái lập chuẩn MRC-MIN / MRC-MAX & ma trận cô lập R0–R3
    │   │   │   ├── 52300043_52300134.py  # Bản tái lập chính (R3: sửa 6 sai lệch + phá hòa + tối ưu cấu trúc)
    │   │   │   ├── 523_repro.py          # Bản R0 (sửa 6 sai lệch, không phá hòa, không tối ưu cấu trúc)
    │   │   │   ├── 523_tiebreak_only.py  # Bản R1 (chỉ thêm phá hòa tất định) + đối chiếu 3 chiều
    │   │   │   ├── 523_optstruct_only.py # Bản R2 (chỉ thêm tối ưu cấu trúc dữ liệu)
    │   │   │   ├── reconstruct_and_benchmark.py
    │   │   │   └── verify_r0_r1_r2_r3.py # Thực nghiệm cô lập ma trận 2x2 (R0/R1/R2/R3)
    │   │   ├── DM_Incremental_MRC/       # Phiên bản v1 (đóng băng làm baseline trước cải tiến)
    │   │   │   ├── mrc_core.py
    │   │   │   ├── dm_mrc.py
    │   │   │   ├── incremental_mrc.py
    │   │   │   ├── dm_incremental_mrc.py
    │   │   │   └── run_experiments.py
    │   │   └── DM_Incremental_MRC_v2/    # Phiên bản v2 hoàn thiện (F_border, Grid Search, Incremental v2)
    │   │       ├── mrc_core_v2.py
    │   │       ├── dm_mrc_v2.py
    │   │       ├── incremental_mrc_v2.py
    │   │       ├── dm_incremental_mrc_v2.py
    │   │       ├── grid_search_weights.py
    │   │       ├── build_sri_variants.py
    │   │       ├── run_experiments_v2.py
    │   │       ├── analyze_incremental_recordlink.py
    │   │       ├── verify_audit_checks.py
    │   │       ├── verify_dm_inc_causal_speedup.py
    │   │       ├── analysis_v1_vs_v2.py
    │   │       ├── plot_results.py
    │   │       ├── generate_thesis_figures.py
    │   │       └── CHANGELOG_v2.md
    │   │
    │   ├── java/                         # Mã nguồn Java SE 25 thuần (không thư viện ngoài, không Maven/Gradle)
    │   │   ├── src/                      # 17 file .java (Server thuật toán, Client thí nghiệm & CLI)
    │   │   ├── analysis/
    │   │   │   └── analyze_and_plot.py   # Script Python tổng hợp bảng & vẽ biểu đồ từ output JSON Java
    │   │   ├── javadoc/                  # Tài liệu Javadoc HTML (mở javadoc/index.html)
    │   │   └── README.md                 # Hướng dẫn chi tiết riêng cho bản Java SE 25
    │   │
    │   └── original_paper_code/          # Mã nguồn tham chiếu từ bài báo gốc (GitHub MRC-main)
    │       ├── MY_MIN.py                 # Mã nguồn MRC-MIN gốc của tác giả
    │       └── MY_MAX.py                 # Mã nguồn MRC-MAX gốc của tác giả
    │
    ├── data/                             # Dữ liệu dùng trong dự án (đã khử trùng lặp dư thừa)
    │   ├── raw_datasets/                 # 6 bộ dữ liệu giao dịch gốc định dạng SPMF
    │   │   ├── chainstoreFIM.txt
    │   │   ├── foodmartFIM.txt
    │   │   ├── mushrooms.txt
    │   │   ├── RecordLink.txt
    │   │   ├── retail.txt
    │   │   └── T10I4D100K.txt
    │   └── reconstructed_datasets/       # 6 bộ dữ liệu đóng băng chuẩn Bảng 6 + sri_variants/
    │       ├── Foodmart_m0.003_n0.006_sri10/
    │       ├── Mushrooms_m0.45_n0.65_sri10/
    │       ├── Retail_m0.005_n0.01_sri25/
    │       ├── T10I4D100K_m0.01_n0.02_sri10/
    │       ├── RecordLink_m0.014_n0.015_sri10/
    │       ├── Chainstore_m0.009_n0.012_sri10/
    │       ├── sri_variants/             # 210 biến thể SRI + Foodmart_ge2, Chainstore_ge2 + manifest.json
    │       └── *.json                    # Bảng đối chiếu 3 chiều & cô lập R0–R3 đã chạy sẵn
    │
    ├── results/                          # Kết quả thực nghiệm & biểu đồ đối chiếu với báo cáo
    │   ├── python_v1/                    # JSON kết quả DM-MRC / Incremental v1
    │   ├── python_v2/                    # JSON, comparison_v1_vs_v2.md, figures/, figures_thesis/
    │   └── java/                         # JSON, summary.md và figures/ từ PPRIM Java SE 25
    │
    ├── tools/                            # Công cụ/script tiện ích biên dịch & tái lập tự động
    │   ├── reproduce_all.py              # Script tái lập pipeline thực nghiệm Python
    │   ├── build_and_run_java.ps1        # Biên dịch Java vào thư mục tạm & chạy CLI (Windows)
    │   └── build_and_run_java.sh         # Biên dịch Java vào thư mục tạm & chạy CLI (Linux/macOS)
    │
    └── readme.txt                        # File hướng dẫn này

Ghi chú: Toàn bộ đường dẫn tương đối trong mã nguồn Python và Java trong thư mục
nộp bài đã được đồng bộ với cấu trúc mới ở trên để chạy trực tiếp độc lập.

2. YÊU CẦU MÔI TRƯỜNG
--------------------------------------------------------------------------------
- Python 3.10+ (đã kiểm thử với Python 3.11.9)
  - Thuật toán lõi MRC / DM-MRC / Incremental MRC chỉ dùng thư viện chuẩn Python.
  - Vẽ biểu đồ cần thêm: numpy, matplotlib
      pip install numpy matplotlib
- Java SE 25 (JDK 25: javac & java trong PATH; đã kiểm thử với OpenJDK 25.0.5.1)
  - Không dùng thư viện .jar bên ngoài, không dùng Maven/Gradle.

3. HƯỚNG DẪN CHẠY PHẦN PYTHON
--------------------------------------------------------------------------------
Mở terminal tại thư mục: 52300043_52300134/source_code/

  # Kiểm chứng nhanh Bảng 1–4 trong bài báo gốc (< 1 giây):
  python tools/reproduce_all.py table14

  # Tái lập kiểm chứng bản MRC chuẩn (52300043_52300134.py):
  python -B Source/python/MRC/52300043_52300134.py

  # Tái lập bảng so sánh 5 phiên bản:
  python tools/reproduce_all.py compare

  # Vẽ lại toàn bộ biểu đồ Python (lưu vào results/python_v2/figures/):
  python tools/reproduce_all.py plot

  # Chạy 10 kiểm chứng phản biện (audit checks):
  python tools/reproduce_all.py audit

  # Xem danh sách đầy đủ các bước tái lập:
  python tools/reproduce_all.py

  # Chạy toàn bộ pipeline (lưu ý mất nhiều giờ do bộ Chainstore ~1,11 triệu giao dịch):
  python tools/reproduce_all.py --all

Lưu ý: dùng cờ -B hoặc PYTHONDONTWRITEBYTECODE=1 nếu không muốn sinh thư mục __pycache__/.

4. HƯỚNG DẪN BIÊN DỊCH & CHẠY PHẦN JAVA SE 25
--------------------------------------------------------------------------------
Mở terminal tại thư mục: 52300043_52300134/source_code/

Cách A — Dùng script tiện ích trong tools/ (biên dịch ra thư mục tạm, giữ sạch source):
  # Windows PowerShell:
  .\tools\build_and_run_java.ps1 table14
  .\tools\build_and_run_java.ps1 benchmark Foodmart Mushrooms
  .\tools\build_and_run_java.ps1 grid RecordLink near_delta
  .\tools\build_and_run_java.ps1 sri-ge2
  .\tools\build_and_run_java.ps1 incremental Foodmart Mushrooms
  # Hoặc mở menu tương tác (không truyền tham số):
  .\tools\build_and_run_java.ps1

  # Linux / macOS / Git Bash:
  bash tools/build_and_run_java.sh table14

Cách B — Biên dịch & chạy thủ công tại Source/java/:
  cd Source/java
  javac -encoding UTF-8 -d bin src/*.java
  java -Xmx4g -cp bin CliApplication table14
  java -Xmx4g -cp bin CliApplication benchmark Foodmart Mushrooms
  java -Xmx4g -cp bin CliApplication incremental Foodmart Mushrooms

  # Tổng hợp bảng & vẽ biểu đồ từ kết quả JSON trong results/java/:
  python analysis/analyze_and_plot.py

  # Xem tài liệu Javadoc:
  Mở file Source/java/javadoc/index.html bằng trình duyệt.

  # Tạo lại Javadoc (tùy chọn):
  javadoc -encoding UTF-8 -charset UTF-8 -docencoding UTF-8 -private -d javadoc src/*.java

5. HƯỚNG DẪN CHẠY THAM CHIẾU MÃ NGUỒN BÀI BÁO GỐC
--------------------------------------------------------------------------------
Mã nguồn gốc từ GitHub của tác giả được lưu nguyên trạng tại:
  Source/original_paper_code/MY_MIN.py
  Source/original_paper_code/MY_MAX.py

Hai file này được nạp tự động khi chạy các script đối chiếu trong Source/python/MRC/
(523_tiebreak_only.py, reconstruct_and_benchmark.py, verify_r0_r1_r2_r3.py).

6. THÔNG TIN DỮ LIỆU ĐÃ ĐÓNG GÓI
--------------------------------------------------------------------------------
- 6 bộ dữ liệu chuẩn theo Bảng 6 của bài báo (100% giao dịch SPMF):
  1. Foodmart   : [m=0.003, n=0.006), |SRI|=10, seed0..4
  2. Mushrooms  : [m=0.45,  n=0.65),  |SRI|=10, seed0..4
  3. Retail     : [m=0.005, n=0.01),  |SRI|=25, seed0..4
  4. T10I4D100K : [m=0.01,  n=0.02),  |SRI|=10, seed0..4
  5. RecordLink : [m=0.014, n=0.015), |SRI|=10, seed0
  6. Chainstore : [m=0.009, n=0.012), |SRI|=10, seed0
- 2 bộ mở rộng có độ dài |sri| >= 2 trong data/reconstructed_datasets/sri_variants/:
  - Foodmart_ge2   : [0.0005, 0.0015), |SRI|=10
  - Chainstore_ge2 : [0.001,  0.003),  |SRI|=10
- Các chỉ số đánh giá chính: HF (Hiding Failure = 0), MC (Misses Cost),
  AC (Artificial Cost), ISS (Itemset/Information Similarity), DSS (Database Structure Similarity).
  Lưu ý: Các thư mục thử nghiệm ngưỡng cũ trùng lặp file dữ liệu lớn đã được loại bỏ
  để gói nộp gọn nhẹ mà không ảnh hưởng khả năng tái lập.

================================================================================
Hết hướng dẫn.
================================================================================
