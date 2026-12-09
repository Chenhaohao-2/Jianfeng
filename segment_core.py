# -*- coding: utf-8 -*-
"""信息完整度分层的指标计算（纯函数，便于单测与复用）

口径与项目一致：
    期望成本/笔 = (误报数 × 5 + 漏报数 × 150) / 交易总数
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

C_FP = 5.0
C_FN = 150.0


def best_operating_point(y: np.ndarray, p: np.ndarray, c_fp: float = C_FP,
                         c_fn: float = C_FN) -> dict:
    """在全部切点上精确搜索成本最优阈值（不是网格搜索）。"""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    tp = np.cumsum(y[order])
    k = np.arange(1, n + 1)
    fp = k - tp
    fraud = int(y.sum())
    cost = (fp * c_fp + (fraud - tp) * c_fn) / n
    cost_all_pass = fraud * c_fn / n

    best_k = int(np.argmin(cost))          # 0-based，对应前 best_k+1 笔
    if cost[best_k] >= cost_all_pass:
        return dict(k=0, thr=1.01, cost=float(cost_all_pass), tp=0, fp=0,
                    recall=0.0, precision=0.0, cost_all_pass=float(cost_all_pass))
    return dict(
        k=best_k + 1,
        thr=float(p_sorted[best_k]),
        cost=float(cost[best_k]),
        tp=int(tp[best_k]),
        fp=int(fp[best_k]),
        recall=float(tp[best_k] / fraud),
        precision=float(tp[best_k] / (best_k + 1)),
        cost_all_pass=float(cost_all_pass),
    )


def topk_precision(y: np.ndarray, p: np.ndarray, k: int) -> float:
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(p, dtype=float), kind="mergesort")
    return float(y[order][:k].mean()) if k else 0.0


def k_for_recall(y: np.ndarray, p: np.ndarray, target: float = 0.8) -> int:
    """要达到 target 的目标召回率，最少要复核前 K 笔。"""
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(p, dtype=float), kind="mergesort")
    tp = np.cumsum(y[order])
    need = int(np.ceil(y.sum() * target))
    if need <= 0:
        return 0
    return int(min(np.searchsorted(tp, need) + 1, len(y)))


def recall_review_curve(y: np.ndarray, p: np.ndarray, max_points: int = 400):
    """累计捕获率 vs 复核率曲线（两个轴都按组内归一，可跨组比较）。"""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    tp = np.cumsum(y[order]) / max(int(y.sum()), 1)
    review_rate = np.arange(1, len(y) + 1) / len(y)
    if len(y) > max_points:
        idx = np.unique(np.linspace(0, len(y) - 1, max_points).astype(int))
        review_rate, tp = review_rate[idx], tp[idx]
    return review_rate, tp


def group_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """单组的完整指标。lift = PR-AUC / 正类占比，用于跨组比较。"""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    prev = float(y.mean()) if len(y) else 0.0
    ap = float(average_precision_score(y, p)) if y.sum() > 0 and y.sum() < len(y) else 0.0
    op = best_operating_point(y, p)
    return {
        "n": int(len(y)),
        "fraud": int(y.sum()),
        "prevalence": prev,
        "pr_auc": ap,
        "lift": (ap / prev) if prev > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if y.sum() > 0 and y.sum() < len(y) else 0.0,
        "top100_precision": topk_precision(y, p, 100),
        "top500_precision": topk_precision(y, p, 500),
        "best": op,
        "recall_lift_vs_base": (op["recall"] / prev) if prev > 0 else 0.0,
    }


def pr_points(y: np.ndarray, p: np.ndarray, max_points: int = 600):
    prec, rec, _ = precision_recall_curve(np.asarray(y).astype(int),
                                          np.asarray(p, dtype=float))
    if len(rec) > max_points:
        idx = np.linspace(0, len(rec) - 1, max_points).astype(int)
        rec, prec = rec[idx], prec[idx]
    return rec, prec


def at_threshold(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    fraud = int(y.sum())
    return {
        "flag": int(pred.sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "recall": tp / fraud if fraud else 0.0,
        "precision": tp / max(int(pred.sum()), 1),
        "cost_per": (fp * C_FP + fn * C_FN) / len(y),
    }
