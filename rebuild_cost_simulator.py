# -*- coding: utf-8 -*-
"""重算成本策略模拟器离线曲线（轻量版，不依赖原始大表与模型重训）。

输入：data/app/ieee_test_scored.csv（已由 409 特征增强版 ieee_lgbm_latest.pkl 离线打分）
口径：对每个成本比在全部切点上精确搜索成本最优阈值，与 segment_core / 成本模拟器页一致。
输出：outputs/fraud/extensions/cost_simulator.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from segment_core import best_operating_point

ROOT = Path(__file__).resolve().parent
SCORED = ROOT / "data/app" / "ieee_test_scored.csv"
OUT = ROOT / "outputs" / "fraud" / "extensions" / "cost_simulator.csv"

C_FP = 5.0
RATIOS = [10, 20, 30, 50, 75, 100]   # C_FN / C_FP；30 即基准 150/5


def main() -> None:
    d = pd.read_csv(SCORED)
    y = d["isFraud"].astype(int).values
    score = d["prob"].values
    n = len(y)
    n_pos = int(y.sum())

    rows = []
    for ratio in RATIOS:
        c_fn = C_FP * ratio
        op = best_operating_point(y, score, c_fp=C_FP, c_fn=c_fn)
        tp, fp = op["tp"], op["fp"]
        fn = n_pos - tp
        rows.append({
            "cost_ratio": ratio,
            "c_fp": C_FP,
            "c_fn": c_fn,
            "threshold": op["thr"],
            "exp_cost": op["cost"],
            "recall": op["recall"],
            "precision": op["precision"],
            "flag_rate": op["k"] / n if n else 0.0,
            "fp": fp,
            "fn": fn,
        })
        print(f"成本比 {ratio:3d}:1  阈值={op['thr']:.4f} 召回={op['recall']:.3f} "
              f"报警率={rows[-1]['flag_rate']:.3f} 成本={op['cost']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n已输出: {OUT}")


if __name__ == "__main__":
    main()
