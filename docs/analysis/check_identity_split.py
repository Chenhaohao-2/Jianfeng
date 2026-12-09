# -*- coding: utf-8 -*-
"""验证一个比「识别数据集」更有业务含义的分流维度：信息完整度（有无身份数据）。

如果「有身份信息」与「无身份信息」两组的最优处理方式差异明显，
那"按数据条件分流到不同处理器"这个想法就有了真实落点。
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = r"D:\机器学习\欺诈项目\_latest\交易欺诈检测_项目交接包\02_前端系统_鉴锋\data\app"
IDF = r"D:\机器学习\欺诈项目\data\fraud\ieee\train_identity.csv"

app = pd.read_csv(BASE + r"\ieee_test_scored.csv")
ident = pd.read_csv(IDF, usecols=["TransactionID"])
ident["has_id"] = 1

df = app.merge(ident, on="TransactionID", how="left")
df["has_id"] = df["has_id"].fillna(0).astype(int)

f_all = df["isFraud"].to_numpy().astype(int)
p_all = df["prob"].to_numpy()
C_FP, C_FN = 5.0, 150.0


def stats(sub, name):
    f = sub["isFraud"].to_numpy().astype(int)
    p = sub["prob"].to_numpy()
    n = len(sub)
    order = np.argsort(-p)
    srt = p[order]
    tp_cum = np.cumsum(f[order])
    k = np.arange(1, n + 1)
    fp_cum = k - tp_cum
    cost = ((fp_cum * C_FP) + ((f.sum() - tp_cum) * C_FN)) / n
    best = int(np.argmin(np.append(f.sum() * C_FN / n, cost)))
    top100 = int(tp_cum[min(100, n) - 1])
    print(f"\n[{name}]  {n:,} 笔，欺诈 {f.sum():,} 笔（{f.mean()*100:.2f}%）")
    print(f"  PR-AUC   {average_precision_score(f, p):.4f}")
    print(f"  ROC-AUC  {roc_auc_score(f, p):.4f}")
    print(f"  成本/笔  最优 {min(cost.min(), f.sum()*C_FN/n):.4f}   全放行 {f.sum()*C_FN/n:.4f}")
    print(f"  Top100   命中 {top100} 笔，精确率 {top100/max(min(100,n),1)*100:.1f}%")
    if best > 0:
        print(f"  最优阈值 {srt[best-1]:.4f} → 拦 {best:,} 笔，"
              f"捕获 {tp_cum[best-1]/f.sum()*100:.1f}%")
    return average_precision_score(f, p)


print("=" * 72)
print("按「有无身份数据（identity）」切分同一批测试交易")
print("=" * 72)
print(f"整体: {len(df):,} 笔，有身份数据 {int(df.has_id.sum()):,} 笔"
      f"（{df.has_id.mean()*100:.1f}%）")

ap_all = stats(df, "全部")
ap_has = stats(df[df.has_id == 1], "有身份数据（设备/浏览器/版本可见）")
ap_no = stats(df[df.has_id == 0], "无身份数据（只剩交易与聚合特征）")

print("\n" + "=" * 72)
print("差异")
print("=" * 72)
print(f"  有身份组 PR-AUC {ap_has:.4f} vs 无身份组 {ap_no:.4f}，差 {ap_has-ap_no:+.4f}")
print(f"  两组欺诈率: 有身份 {df[df.has_id==1].isFraud.mean()*100:.2f}% "
      f"vs 无身份 {df[df.has_id==0].isFraud.mean()*100:.2f}%")
