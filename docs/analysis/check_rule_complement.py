# -*- coding: utf-8 -*-
"""补充：规则与模型是否互补（规则抓到的欺诈里，有多少是模型 Top-K 漏掉的）。"""
import numpy as np
import pandas as pd

BASE = r"D:\机器学习\欺诈项目\_latest\交易欺诈检测_项目交接包\02_前端系统_鉴锋\data\app"
df = pd.read_csv(BASE + r"\ieee_test_scored.csv")
f = df["isFraud"].to_numpy().astype(int)
p = df["prob"].to_numpy()
n = len(df)

rule = ((df["ProductCD"] == "C") & (df["hour"].isin([7, 8]))).to_numpy()


def topk(k):
    s = np.zeros(n, bool)
    s[np.argsort(-p)[:k]] = True
    return s


print(f"IEEE 测试集 {n:,} 笔，欺诈 {f.sum():,} 笔")
print(f"规则（C 产品 & 7–8 点）命中 {rule.sum():,} 笔，其中欺诈 {int((rule & (f==1)).sum())} 笔")

for K in (100, 500, 1000, 5000):
    m = topk(K)
    inter = (rule & m)
    only_rule = rule & ~m
    print(f"\n模型 Top{K}:")
    print(f"  模型命中欺诈 {int((m & (f==1)).sum())} 笔")
    print(f"  规则∩模型     {int(inter.sum()):>5} 笔（其中欺诈 {int((inter & (f==1)).sum())}）")
    print(f"  规则独有      {int(only_rule.sum()):>5} 笔（其中欺诈 {int((only_rule & (f==1)).sum())}）")
    print(f"  → 规则能补模型漏掉的欺诈 {int((only_rule & (f==1)).sum())} 笔")

# 如果给规则单独开一个"小队列"（不占模型预算），性价比如何
rule_fraud = int((rule & (f == 1)).sum())
print(f"\n给规则单开队列：{rule.sum()} 笔人工复核，抓到 {rule_fraud} 笔欺诈，"
      f"精确率 {rule_fraud/rule.sum()*100:.1f}%，"
      f"每抓 1 笔花费 {(rule.sum()-rule_fraud)*5/rule_fraud:.1f} 元的误报成本")
