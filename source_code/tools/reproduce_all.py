"""
Script tái lập toàn bộ kết quả thực nghiệm của đồ án từ đầu (hoặc chạy lẻ từng bước).
Lưu ý: chạy --all trên 6 bộ (đặc biệt Chainstore) mất nhiều giờ.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_DIR = os.path.join(ROOT, "Source", "python")

STEPS = {
    "table14": (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "run_experiments_v2.py", "--table-only"]),
    "3way":    (os.path.join(PY_DIR, "MRC"),                   [sys.executable, "-B", "523_tiebreak_only.py"]),
    "r0_iso":  (os.path.join(PY_DIR, "MRC"),                   [sys.executable, "-B", "verify_r0_r1_r2_r3.py"]),
    "v1":      (os.path.join(PY_DIR, "DM_Incremental_MRC"),    [sys.executable, "-B", "run_experiments.py"]),
    "grid":    (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "grid_search_weights.py"]),
    "sri_var": (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "build_sri_variants.py"]),
    "v2":      (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "run_experiments_v2.py"]),
    "rl_inc":  (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "analyze_incremental_recordlink.py"]),
    "audit":   (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "verify_audit_checks.py"]),
    "causal":  (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "verify_dm_inc_causal_speedup.py"]),
    "compare": (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "analysis_v1_vs_v2.py"]),
    "plot":    (os.path.join(PY_DIR, "DM_Incremental_MRC_v2"), [sys.executable, "-B", "plot_results.py"]),
}


def run_step(name):
    cwd, cmd = STEPS[name]
    print(f"=== [{name}] cwd={cwd} | cmd={' '.join(cmd)} ===")
    subprocess.run(cmd, cwd=cwd, check=True)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg in STEPS:
        run_step(arg)
    elif arg == "--all":
        for key in STEPS:
            run_step(key)
    else:
        print("Usage: python reproduce_all.py [--all | " + " | ".join(STEPS.keys()) + "]")
