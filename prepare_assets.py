# -*- coding: utf-8 -*-
"""为「数据接入分诊」页准备演示样本，为「信息完整度分层」页准备身份数据清单。

产物：
  demo_samples/credit_sample.csv   —— 信用卡原始样例（含 Class 标签列）
  demo_samples/ieee_sample.csv     —— IEEE-CIS 原始样例（394 列）
  data/app/ieee_identity_ids.csv   —— 测试集中「带身份数据」的 TransactionID 清单
"""
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\机器学习\欺诈项目")
APP = ROOT / "鉴锋_拓展"
RAW_CREDIT = ROOT / "data/fraud/creditcard.csv"
RAW_IEEE = ROOT / "data/fraud/ieee/train_transaction.csv"
RAW_IDENT = ROOT / "data/fraud/ieee/train_identity.csv"
APP_IEEE = APP / "data/app/ieee_test_scored.csv"

out_samples = APP / "demo_samples"
out_samples.mkdir(parents=True, exist_ok=True)

# ---------- 1) 信用卡样例：从「测试期」均匀抽样 15000 笔 ----------
# 只取时间切分的测试期（Time > 70% 分位），避免把训练期样本拿去演示打分造成"看起来很好"的假象
credit = pd.read_csv(RAW_CREDIT)
cut = credit["Time"].quantile(0.7)
test_part = credit[credit["Time"] > cut]
sample_c = test_part.sample(15_000, random_state=42).reset_index(drop=True)
sample_c.to_csv(out_samples / "credit_sample.csv", index=False)
print(f"credit_sample.csv       {sample_c.shape[0]:>5} 行 × {sample_c.shape[1]} 列，"
      f"欺诈 {int(sample_c.Class.sum())} 笔（{sample_c.Class.mean()*100:.3f}%，"
      f"取自测试期，未参与训练）")

# ---------- 2) IEEE 样例：前 5000 笔（按时间顺序），保留全部列 ----------
ieee = pd.read_csv(RAW_IEEE, nrows=5000)
ieee.to_csv(out_samples / "ieee_sample.csv", index=False)
print(f"ieee_sample.csv         {ieee.shape[0]:>5} 行 × {ieee.shape[1]} 列，"
      f"欺诈 {int(ieee.isFraud.sum())} 笔")

# ---------- 3) 身份数据清单（只保留出现在测试集里的 ID） ----------
ident = pd.read_csv(RAW_IDENT, usecols=["TransactionID"])
scored = pd.read_csv(APP_IEEE, usecols=["TransactionID"])
has_id = scored.merge(ident.assign(has_id=1), on="TransactionID", how="left")
has_id["has_id"] = has_id["has_id"].fillna(0).astype(int)
has_id.to_csv(APP / "data/app/ieee_identity_flag.csv", index=False)
print(f"ieee_identity_flag.csv  {len(has_id):>5} 行，有身份数据 "
      f"{int(has_id.has_id.sum()):,} 笔（{has_id.has_id.mean()*100:.1f}%）")

print("\n完成。")
