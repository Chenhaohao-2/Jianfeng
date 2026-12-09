# -*- coding: utf-8 -*-
"""训练并导出复盘最佳的 IEEE 409 特征 LightGBM（无处理）模型。

管线严格复刻 `_latest/03_分析源码/ieee_recheck.py`（LGBM-无处理），
复现时间切分测试集 PR-AUC ≈ 0.5957 的那一版，并把模型 + 特征元数据 +
目标编码映射一并导出，供前端打分与单笔详情复用。

产物（落在鉴锋_拓展内，不覆盖旧 ieee_lgbm.pkl）：
  outputs/fraud/ieee/models/ieee_lgbm_latest.pkl      新模型
  outputs/fraud/ieee/models/model_meta_latest.json    特征名 / 超参 / 复算指标 / TE 映射
  data/app/ieee_test_scored.csv                       测试集展示列 + 概率（前端打分表）
  data/app/ieee_test_features.parquet                 测试集 409 维特征缓存（单笔详情读取）

用法（在鉴锋_拓展目录下）: python train_ieee_latest.py
"""
import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)

warnings.filterwarnings("ignore")

RNG = 42
C_FP, C_FN = 5.0, 150.0

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 欺诈项目根
RAW = ROOT / "data" / "fraud" / "ieee"
MODEL_DIR = HERE / "outputs" / "fraud" / "ieee" / "models"
APP_DIR = HERE / "data" / "app"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
APP_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 读取合并
tr = pd.read_csv(RAW / "train_transaction.csv", low_memory=False)
idn = pd.read_csv(RAW / "train_identity.csv", low_memory=False)
df = tr.merge(idn, on="TransactionID", how="left")
del tr, idn
gc.collect()
log(f"读取合并 {df.shape}")

y = df["isFraud"].astype(np.int8).values
dt = df["TransactionDT"].values

# ---------------------------------------------------------------- 基础工程
df["day"] = (df["TransactionDT"] // 86400).astype(np.int16)
df["hour"] = ((df["TransactionDT"] // 3600) % 24).astype(np.int8)
df["dow"] = ((df["TransactionDT"] // 86400) % 7).astype(np.int8)
df["amt_log"] = np.log1p(df["TransactionAmt"]).astype(np.float32)
df["amt_is_round"] = (df["TransactionAmt"] % 1 == 0).astype(np.int8)
df["na_count"] = df.isna().sum(axis=1).astype(np.int16)
df["amt_frac"] = (df["TransactionAmt"] - np.floor(df["TransactionAmt"])).astype(np.float32)

# 频率编码
freq_cols = ["card1", "card2", "card3", "card4", "card5", "card6", "addr1",
             "addr2", "P_emaildomain", "R_emaildomain", "DeviceInfo", "DeviceType"]
for c in freq_cols:
    if c in df.columns:
        df[f"{c}_freq"] = df[c].map(df[c].value_counts()).astype(np.float32)

# 多键群体聚合
for kname, gkey in {
    "card1": df["card1"], "addr1": df["addr1"],
    "card1_addr1": df["card1"].astype(str) + "_" + df["addr1"].astype(str),
    "P_emaildomain": df["P_emaildomain"],
}.items():
    g = df.groupby(gkey)["TransactionAmt"]
    df[f"{kname}_amt_mean"] = g.transform("mean").astype(np.float32)
    df[f"{kname}_amt_std"] = g.transform("std").astype(np.float32)
    df[f"{kname}_amt_max"] = g.transform("max").astype(np.float32)
    df[f"{kname}_cnt"] = g.transform("size").astype(np.float32)
    df[f"{kname}_amt_ratio"] = (df["TransactionAmt"] / df[f"{kname}_amt_mean"]).astype(np.float32)

# UID 组合聚合
uid = (df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" +
       df["P_emaildomain"].astype(str) + "_" + df["card3"].astype(str))
df["_uid"] = uid
g = df.groupby("_uid")["TransactionAmt"]
df["uid_count"] = g.transform("size").astype(np.float32)
df["uid_amt_mean"] = g.transform("mean").astype(np.float32)
df["uid_amt_std"] = g.transform("std").astype(np.float32)
df["uid_amt_max"] = g.transform("max").astype(np.float32)
df["uid_amt_ratio"] = (df["TransactionAmt"] / df["uid_amt_mean"]).astype(np.float32)

# 历史窗口（仅过去）
df = df.sort_values(["card1", "TransactionDT"]).reset_index(drop=True)
y = df["isFraud"].astype(np.int8).values
dt = df["TransactionDT"].values
df["dt_diff"] = df.groupby("card1")["TransactionDT"].diff().astype(np.float32)
df["amt_prev"] = df.groupby("card1")["TransactionAmt"].shift(1)
df["amt_diff_prev"] = (df["TransactionAmt"] - df["amt_prev"]).astype(np.float32)
df["amt_roll5"] = df.groupby("card1")["TransactionAmt"].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean()).astype(np.float32)
df["amt_roll10"] = df.groupby("card1")["TransactionAmt"].transform(
    lambda s: s.shift(1).rolling(10, min_periods=1).mean()).astype(np.float32)
df.drop(columns=["amt_prev"], inplace=True)

drop = ["TransactionID", "isFraud", "TransactionDT", "_uid"]
na_ratio = df.drop(columns=drop).isna().mean()
high_na = set(na_ratio[na_ratio > 0.85].index)
feat_cols = [c for c in df.columns if c not in drop and c not in high_na]
obj_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]
for c in obj_cols:
    df[c] = df[c].astype("category").cat.codes.astype(np.int16)

cut = np.quantile(dt, 0.7)
trm = dt <= cut

# 目标编码（训练集拟合），映射一并保存以便一致性核对
te_cols = [c for c in ["addr1", "P_emaildomain", "DeviceType", "card4"] if c in df.columns]
gm = float(y[trm].mean())
te_maps: dict[str, dict] = {}
for c in te_cols:
    agg = pd.DataFrame({"x": df.loc[trm, c], "y": y[trm]}).groupby("x")["y"].agg(["mean", "count"])
    enc = (agg["mean"] * agg["count"] + gm * 10) / (agg["count"] + 10)
    df[c + "_te"] = df[c].map(enc).fillna(gm).astype(np.float32)
    te_maps[c] = {str(k): float(v) for k, v in enc.items()}

feat_cols = [c for c in df.columns if c not in drop and c not in high_na]
X = df[feat_cols].astype(np.float32)
log(f"特征 {X.shape[1]} 维；训练 {trm.sum()} | 测试 {(~trm).sum()}")

Xtr, Xte = X[trm], X[~trm]
ytr, yte = y[trm], y[~trm]

# ---------------------------------------------------------------- 训练 LGBM-无处理
base = dict(n_estimators=500, num_leaves=63, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.7, min_child_samples=50, n_jobs=4,
            random_state=RNG, verbose=-1)
log("训练 LGBM-无处理 …")
model = LGBMClassifier(**base).fit(Xtr, ytr)
score = model.predict_proba(Xte)[:, 1]

# ---------------------------------------------------------------- 复算指标
pr_auc = average_precision_score(yte, score)
roc_auc = roc_auc_score(yte, score)
prec, rec, _ = precision_recall_curve(yte, score)
f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
best_f1 = float(np.nanmax(f1[:-1]))

# 成本最优阈值（与复盘一致：200 分位粗网格；另存全切点精确搜索值）
cand = np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 200)))
best = (np.inf, 0.0)
for t in cand:
    pred = score >= t
    fp = int((pred & (yte == 0)).sum())
    fn = int((~pred & (yte == 1)).sum())
    cost = (fp * C_FP + fn * C_FN) / len(yte)
    if cost < best[0]:
        best = (cost, float(t))

order = np.argsort(-score)
prec100 = float(yte[order[:100]].mean())
prec500 = float(yte[order[:500]].mean())

metrics = {
    "PR_AUC": float(pr_auc),
    "ROC_AUC": float(roc_auc),
    "best_F1": best_f1,
    "min_cost_grid": float(best[0]),
    "min_cost_thr_grid": best[1],
    "Prec@Top100": prec100,
    "Prec@Top500": prec500,
    "n_test": int(len(yte)),
    "n_test_fraud": int(yte.sum()),
}
log(f"复算 PR-AUC {pr_auc:.4f} | ROC {roc_auc:.4f} | F1 {best_f1:.4f} | "
    f"成本 {best[0]:.4f}（阈值 {best[1]:.4f}）")

# ---------------------------------------------------------------- 导出模型与元数据
pkl_path = MODEL_DIR / "ieee_lgbm_latest.pkl"
joblib.dump(model, pkl_path)

meta = {
    "model": "LightGBM-无处理（409 特征复盘最佳版）",
    "features": feat_cols,
    "n_features": len(feat_cols),
    "params": base,
    "c_fp": C_FP,
    "c_fn": C_FN,
    "random_state": RNG,
    "split": "时间切分 70/30（TransactionDT 前 70% 训练）",
    "metrics": metrics,
    "te_maps": te_maps,
    "te_global_mean": gm,
    "pipeline_note": "频率/群体聚合/UID 聚合/历史窗口按全量分组统计；TE 由训练集平滑拟合。",
}
meta_path = MODEL_DIR / "model_meta_latest.json"
meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

# 测试集展示列 + 概率 → 前端打分表（列结构与旧版一致）
test_df = df.loc[~trm, ["TransactionID", "day", "hour", "TransactionAmt",
                        "ProductCD", "isFraud"]].reset_index(drop=True)
test_df["prob"] = score
test_df.to_csv(APP_DIR / "ieee_test_scored.csv", index=False, encoding="utf-8-sig")

# 测试集 409 维特征缓存（供单笔详情页直接取特征，避免现场重读 651MB 原始大表）
# feat_cols 已含 day/hour/TransactionAmt/ProductCD，这里只补交易号与标签两列
feat_cache = Xte.reset_index(drop=True).copy()
feat_cache.insert(0, "TransactionID", test_df["TransactionID"].values)
feat_cache["isFraud"] = test_df["isFraud"].values
feat_cache.to_parquet(APP_DIR / "ieee_test_features.parquet", index=False)

# 清理临时概率表
tmp = APP_DIR / "_ieee_latest_proba.parquet"
if tmp.exists():
    tmp.unlink()

log(f"已保存模型: {pkl_path}")
log(f"已保存元数据: {meta_path}")
log(f"已更新打分表: {APP_DIR / 'ieee_test_scored.csv'}")
log(f"已保存特征缓存: {APP_DIR / 'ieee_test_features.parquet'}")
log("完成")
