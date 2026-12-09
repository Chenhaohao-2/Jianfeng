# -*- coding: utf-8 -*-
"""离线自测：分诊引擎与分层指标，不依赖 Streamlit。"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import joblib  # noqa: E402

from segment_core import group_metrics  # noqa: E402
from triage_core import build_credit_features, diagnose  # noqa: E402

APP = Path(__file__).resolve().parent

print("=" * 70)
print("[1] 分诊引擎")
print("=" * 70)

cases = {
    "信用卡原始样例": pd.read_csv(APP / "demo_samples/credit_sample.csv"),
    "IEEE 原始样例": pd.read_csv(APP / "demo_samples/ieee_sample.csv", nrows=300),
    "已打分·IEEE": pd.read_csv(APP / "data/app/ieee_test_scored.csv"),
    "已打分·信用卡": pd.read_csv(APP / "data/app/creditcard_test_scored.csv"),
}

# 对抗样本：把 IEEE 的列名改成信用卡的列名
adv = pd.read_csv(APP / "demo_samples/ieee_sample.csv", nrows=300).rename(
    columns={"TransactionDT": "Time", "TransactionAmt": "Amount"})
cases["对抗样本（IEEE 改名成信用卡）"] = adv

for name, df in cases.items():
    r = diagnose(df)
    print(f"\n{name}  ({df.shape[0]:,} 行 × {df.shape[1]} 列)")
    print(f"  → verdict={r['verdict']:14s} status={r['status']:7s} 可打分={r['can_score']}")
    for c in r["checks"]:
        print(f"     [{'通过' if c['ok'] else '不通过'}] {c['name']}: "
              f"期望 {c['expect']} / 实测 {c['actual']}")
    for note in r["notes"]:
        print(f"     · {note[:70]}...")

print()
print("=" * 70)
print("[2] 信用卡样例打分（验证路由后确实能算）")
print("=" * 70)
model = joblib.load(APP / "outputs/fraud/models/fraud_best.pkl")
model.n_jobs = 1
cs = cases["信用卡原始样例"]
X = build_credit_features(cs)
prob = model.predict_proba(X)[:, 1]
print(f"  打分完成：{len(prob)} 笔，分数范围 {prob.min():.6f} ~ {prob.max():.5f}")
print(f"  带标签，可顺带算：PR-AUC = "
      f"{__import__('sklearn.metrics', fromlist=['average_precision_score']).average_precision_score(cs['Class'], prob):.4f}"
      f"（样例仅 15,000 笔 / 23 笔欺诈，与全集 0.8214 不可直接比）")

print()
print("=" * 70)
print("[3] 信息完整度分层")
print("=" * 70)
ieee = pd.read_csv(APP / "data/app/ieee_test_scored.csv")
flag = pd.read_csv(APP / "data/app/ieee_identity_flag.csv")
df = ieee.merge(flag, on="TransactionID", how="left")
df["has_id"] = df["has_id"].fillna(0).astype(int)

for name, sub in (("全部", df), ("有身份数据", df[df.has_id == 1]), ("无身份数据", df[df.has_id == 0])):
    m = group_metrics(sub["isFraud"], sub["prob"])
    print(f"\n{name}: {m['n']:,} 笔, 欺诈 {m['fraud']:,} ({m['prevalence']*100:.2f}%)")
    print(f"  PR-AUC {m['pr_auc']:.4f}  lift {m['lift']:.2f}x  ROC {m['roc_auc']:.4f}")
    print(f"  Top100 精确 {m['top100_precision']*100:.1f}%  Top500 精确 {m['top500_precision']*100:.1f}%")
    print(f"  最优阈值 {m['best']['thr']:.4f} → 拦 {m['best']['k']:,} 笔, "
          f"捕获 {m['best']['recall']*100:.1f}%, 成本 {m['best']['cost']:.4f}")
