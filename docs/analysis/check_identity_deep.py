# -*- coding: utf-8 -*-
"""把「按信息完整度分流」算准：
1. PR-AUC 的基线不同，要用 lift 比，不能直接比 0.759 vs 0.236
2. 分群阈值 vs 统一阈值，到底能省多少成本
3. 在固定复核预算下，两组的最优投入产出
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BASE = r"D:\机器学习\欺诈项目\_latest\交易欺诈检测_项目交接包\02_前端系统_鉴锋\data\app"
IDF = r"D:\机器学习\欺诈项目\data\fraud\ieee\train_identity.csv"

app = pd.read_csv(BASE + r"\ieee_test_scored.csv")
ident = pd.read_csv(IDF, usecols=["TransactionID"]).assign(has_id=1)
df = app.merge(ident, on="TransactionID", how="left")
df["has_id"] = df["has_id"].fillna(0).astype(int)

C_FP, C_FN = 5.0, 150.0


def best_cost(g):
    f = g["isFraud"].to_numpy().astype(int)
    p = g["prob"].to_numpy()
    n = len(g)
    order = np.argsort(-p)
    tp = np.cumsum(f[order])
    k = np.arange(1, n + 1)
    fp = k - tp
    costs = (fp * C_FP + (f.sum() - tp) * C_FN) / n
    all_pass = f.sum() * C_FN / n
    best_k = int(np.argmin(costs))
    return dict(n=n, fraud=int(f.sum()), all_pass=all_pass,
                best_k=best_k, best_cost=float(costs[best_k]),
                thr=float(p[order][best_k]) if best_k else 1.0,
                tp=int(tp[best_k]))


print("=" * 76)
print("1) PR-AUC 要配基线看：lift = PR-AUC / 正类占比")
print("=" * 76)
for name, g in (("有身份数据", df[df.has_id == 1]), ("无身份数据", df[df.has_id == 0]), ("全部", df)):
    prev = g["isFraud"].mean()
    ap = average_precision_score(g["isFraud"], g["prob"])
    print(f"  {name:6s} 正类占比 {prev*100:5.2f}%  PR-AUC {ap:.4f}  "
          f"lift {ap/prev:5.2f}x")

print()
print("=" * 76)
print("2) 统一阈值 vs 分群阈值：期望成本")
print("=" * 76)
g_has, g_no = df[df.has_id == 1], df[df.has_id == 0]
S_has, S_no, S_all = best_cost(g_has), best_cost(g_no), best_cost(df)

n_all = len(df)
cost_grouped = (S_has["best_cost"] * S_has["n"] + S_no["best_cost"] * S_no["n"]) / n_all

print(f"  全局单一阈值 {S_all['thr']:.4f}：拦 {S_all['best_k']:,} 笔，"
      f"成本 {S_all['best_cost']:.4f} 元/笔，捕获 {S_all['tp']/S_all['fraud']*100:.1f}%")
print(f"  分群阈值     有身份 {S_has['thr']:.4f} / 无身份 {S_no['thr']:.4f}："
      f"成本 {cost_grouped:.4f} 元/笔")
print(f"  → 分群比统一省 {(1-cost_grouped/S_all['best_cost'])*100:.2f}%")

print()
print("=" * 76)
print("3) 用统一阈值时，两组的实际表现（说明「一刀切」在哪组失灵）")
print("=" * 76)
for name, g in (("有身份", g_has), ("无身份", g_no)):
    f = g["isFraud"].to_numpy().astype(int)
    hit = g["prob"].to_numpy() >= S_all["thr"]
    print(f"  {name}: 报警 {int(hit.sum()):>6} 笔，捕获 {int((hit&(f==1)).sum())}/{f.sum()} "
          f"= {int((hit&(f==1)).sum())/f.sum()*100:5.1f}%，"
          f"精确率 {int((hit&(f==1)).sum())/max(int(hit.sum()),1)*100:.1f}%")

print()
print("=" * 76)
print("4) 固定复核预算 1000 笔，按两组各自的分数分别取前 K")
print("=" * 76)
for name, g in (("有身份", g_has), ("无身份", g_no)):
    f = g["isFraud"].to_numpy().astype(int)
    p = g["prob"].to_numpy()
    for K in (200, 500):
        top = np.argsort(-p)[:K]
        print(f"  {name} Top{K}: 命中 {int(f[top].sum())}/{K} = "
              f"{f[top].sum()/K*100:5.1f}% 精确率，占全组欺诈的 {f[top].sum()/f.sum()*100:.1f}%")
