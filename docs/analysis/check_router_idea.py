# -*- coding: utf-8 -*-
"""评估「识别分类 → 分流到不同模型」这个想法是否成立。

做三件事：
1. 两个数据集的结构差异到底有多大（列名重叠 / 语义重叠）
2. 如果只给"业务可得"的字段（小时、金额、整额标记），还能不能区分数据来源？
   —— 如果能，说明学到的只是数据集的取数习惯，不是业务属性
3. 换个问法：同一数据集内按"风险形态"分流（规则 + 模型）是否有增益？
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path(r"D:\机器学习\欺诈项目\_latest\交易欺诈检测_项目交接包\02_前端系统_鉴锋\data\app")
CREDIT = pd.read_csv(BASE / "creditcard_test_scored.csv")
IEEE = pd.read_csv(BASE / "ieee_test_scored.csv")

print("=" * 70)
print("[1] 结构差异")
print("=" * 70)
print(f"信用卡侧: {CREDIT.shape[0]:,} 行 × {CREDIT.shape[1]} 列  {list(CREDIT.columns)}")
print(f"IEEE 侧 : {IEEE.shape[0]:,} 行 × {IEEE.shape[1]} 列  {list(IEEE.columns)}")
print(f"列名交集: {sorted(set(CREDIT.columns) & set(IEEE.columns))}")
print(f"列名差集: 信用卡独有 {sorted(set(CREDIT.columns) - set(IEEE.columns))}")
print(f"          IEEE 独有 {sorted(set(IEEE.columns) - set(CREDIT.columns))}")

# 注意：原始特征层面还有更隐蔽的坑 —— 两边都有 V1..V28，但语义完全不同
print("\n原始特征层面（模型真正吃的东西）:")
print("  信用卡模型特征: V1–V28（PCA 主成分）+ amount_log/hour_sin/hour_cos/is_night")
print("  IEEE 模型特征 : TransactionAmt/ProductCD/card1-6/addr/C*/D*/M*/V1–V339/...")
print("  → 两边同名的 V1..V28 共 28 列，但信用卡是 PCA 分量（连续、有正负），")
print("    IEEE 的 V* 是计数类特征（非负整数）。同名不同义。")

print()
print("=" * 70)
print("[2] 只用「业务可得」的字段，能否把两个数据集分开？")
print("=" * 70)


def biz_features(df, amt_col):
    out = pd.DataFrame(index=df.index)
    out["hour"] = df["hour"].astype(float)
    out["amt_log"] = np.log1p(df[amt_col].astype(float))
    amt = df[amt_col].astype(float)
    out["is_round"] = (np.abs(amt - np.round(amt)) < 1e-9).astype(float)
    out["amt_frac"] = (amt - np.floor(amt)).astype(float)
    return out


Xc = biz_features(CREDIT, "Amount")
Xi = biz_features(IEEE, "TransactionAmt")

X = pd.concat([Xc, Xi], ignore_index=True)
y = np.r_[np.zeros(len(Xc)), np.ones(len(Xi))]

print("样本:", X.shape, " 正类(IEEE) 占比: %.3f" % y.mean())
print("\n单字段描述（看业务分布是否可分）:")
for side, d in (("信用卡", Xc), ("IEEE ", Xi)):
    print(f"  {side}: 金额中位数={np.expm1(d['amt_log']).median():8.2f}  "
          f"小时均值={d['hour'].mean():5.2f}  "
          f"整额占比={d['is_round'].mean():.3f}  "
          f"小数部分均值={d['amt_frac'].mean():.4f}")

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold

clf = HistGradientBoostingClassifier(max_iter=200, random_state=42)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
auc = roc_auc_score(y, proba)
acc = ((proba >= 0.5).astype(int) == y).mean()
print(f"\n业务字段分类器（小时/金额log/整额/小数）: AUC={auc:.4f}  准确率={acc:.4f}")

print()
print("=" * 70)
print("[3] 换个问法：同一数据集内按「风险形态」分流（规则先行 + 模型兜底）")
print("=" * 70)

# IEEE：用他们的 EDA 结论构造规则（C 产品欺诈率 11.69%，早 7 点 10.61%）
df = IEEE.copy()
df["amt"] = df["TransactionAmt"].astype(float)
n = len(df)
f = df["isFraud"].to_numpy().astype(int)
p = df["prob"].to_numpy()
fraud = int(f.sum())
print(f"IEEE 测试集: {n:,} 笔，欺诈 {fraud:,} 笔 ({f.mean()*100:.2f}%)")

C_FP, C_FN = 5.0, 150.0


def settle(sel):
    tp = int((sel & (f == 1)).sum())
    fp = int((sel & (f == 0)).sum())
    fn = int((~sel & (f == 1)).sum())
    cost = (fp * C_FP + fn * C_FN) / n
    prec = tp / max(int(sel.sum()), 1)
    return dict(k=int(sel.sum()), tp=tp, fp=fp, prec=prec,
                recall=tp / max(fraud, 1), cost=cost)


def topk_model(k):
    sel = np.zeros(n, bool)
    sel[np.argsort(-p)[:k]] = True
    return sel


def rule_mask():
    return ((df["ProductCD"] == "C") & (df["hour"].isin([7, 8]))).to_numpy()


def hybrid(budget):
    """规则先占坑，剩余预算用模型分数补。"""
    rule = rule_mask()
    need = max(int(budget) - int(rule.sum()), 0)
    sel = rule.copy()
    rest = np.argsort(-p)
    if need:
        extra = [i for i in rest if not sel[i]][:need]
        sel[extra] = True
    return sel


BUDGET = 500
print(f"\n固定复核预算 = {BUDGET} 笔：")
r = settle(rule_mask())
print(f"  纯规则（C 产品 & 7–8 点）      : 占预算 {r['k']:>4} 笔, 命中 {r['tp']:>4}, "
      f"精确 {r['prec']*100:5.1f}%, 捕获 {r['recall']*100:5.1f}%, 成本 {r['cost']:.4f}")
r = settle(topk_model(BUDGET))
print(f"  纯模型 Top{BUDGET}                 : 占预算 {r['k']:>4} 笔, 命中 {r['tp']:>4}, "
      f"精确 {r['prec']*100:5.1f}%, 捕获 {r['recall']*100:5.1f}%, 成本 {r['cost']:.4f}")
r = settle(hybrid(BUDGET))
print(f"  规则先行 + 模型补满 {BUDGET}       : 占预算 {r['k']:>4} 笔, 命中 {r['tp']:>4}, "
      f"精确 {r['prec']*100:5.1f}%, 捕获 {r['recall']*100:5.1f}%, 成本 {r['cost']:.4f}")

print("\n规则本身覆盖多少欺诈（不看预算）:")
rm = rule_mask()
print(f"  规则命中 {int(rm.sum()):,} 笔，其中欺诈 {int((rm & (f == 1)).sum()):,} 笔，"
      f"占全部欺诈 {(rm & (f == 1)).sum()/fraud*100:.1f}%，精确率 {(rm & (f == 1)).sum()/max(int(rm.sum()),1)*100:.1f}%")
