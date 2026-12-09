# -*- coding: utf-8 -*-
"""数据接入分诊引擎（规则，不是分类模型）

设计原则：
1. **正确性路径不用概率模型**。判断"这份数据该走哪个模型"一旦出错，后果是把
   A 数据静默喂进 B 模型、输出一堆看起来正常其实无意义的分数。
   所以这里用确定性的规则 + 显式证据链，而不是"训练一个分类器"。
2. **按语义校验，不按列名校验**。两个数据集都有 V1–V28，但信用卡集是 PCA 主成分
   （连续、大量负值），IEEE 的 V* 是计数类特征（非负整数）。只比列名会把 IEEE
   数据"合法地"送进信用卡模型，不报错、只出错分。
3. 每个判定都给出「期望 / 实测 / 是否通过」，便于在界面上逐条展示，也便于答辩解释。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

V_CREDIT = [f"V{i}" for i in range(1, 29)]

CREDIT_REQUIRED = ["Time", "Amount"] + V_CREDIT
IEEE_REQUIRED = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1"]
CREDIT_SCORED_REQUIRED = ["row_id", "Time", "hour", "Amount", "isFraud", "prob"]
IEEE_SCORED_REQUIRED = ["TransactionID", "hour", "TransactionAmt", "ProductCD", "isFraud", "prob"]

# 各路的元信息：路由到哪个模型、能不能立刻打分
SCHEMA_INFO = {
    "credit_raw": {
        "label": "信用卡集 · 原始明细",
        "model": "RandomForest（fraud_best.pkl，PR-AUC 0.8214）",
        "can_score": True,
        "why": "32 维特征（V1–V28 + 金额对数 + 小时周期 + 夜间标记）可由原始列直接构造",
    },
    "ieee_raw": {
        "label": "IEEE-CIS · 原始交易明细",
        "model": "LightGBM（409 维特征管线，PR-AUC 0.5957）",
        "can_score": False,
        "why": "需要 card/addr 群体聚合、UID 组合、历史窗口、目标编码等 409 维管线，"
               "不在本页实时构造；识别只负责路由，打分由离线管线完成",
    },
    "credit_scored": {
        "label": "信用卡集 · 已打分结果",
        "model": "无需再打分（已含 prob 列）",
        "can_score": False,
        "why": "这是复盘用的带分数据，可直接进入监控复盘页",
    },
    "ieee_scored": {
        "label": "IEEE-CIS · 已打分结果",
        "model": "无需再打分（已含 prob 列）",
        "can_score": False,
        "why": "这是复盘用的带分数据，可直接进入监控复盘页",
    },
}


def fingerprint(df: pd.DataFrame) -> dict:
    """从 DataFrame 抽取判定用的客观证据。"""
    cols = list(df.columns)
    cs = set(cols)
    fp = {
        "n_rows": int(len(df)),
        "n_cols": int(len(cols)),
        "columns": cols,
        "has": {k: (k in cs) for k in [
            "Time", "Amount", "Class",
            "TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1",
            "row_id", "hour", "prob", "isFraud",
        ]},
    }

    vcols = [c for c in V_CREDIT if c in cs]
    fp["v_cols"] = len(vcols)
    if vcols:
        block = df[vcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        block = block[~np.isnan(block)]
        fp["v_neg_ratio"] = float((block < 0).mean()) if block.size else 0.0
        fp["v_int_ratio"] = float(np.isclose(block, np.round(block)).mean()) if block.size else 0.0
        fp["v_min"] = float(block.min()) if block.size else float("nan")
        fp["v_max"] = float(block.max()) if block.size else float("nan")

    tcol = "Time" if "Time" in cs else ("TransactionDT" if "TransactionDT" in cs else None)
    if tcol is not None:
        t = pd.to_numeric(df[tcol], errors="coerce")
        fp["time_col"] = tcol
        fp["time_max"] = float(t.max())
        fp["time_span_days"] = float(t.max() / 86400.0)
    return fp


def _chk(name, expect, actual, ok):
    return {"name": name, "expect": expect, "actual": actual, "ok": bool(ok)}


def diagnose(df: pd.DataFrame) -> dict:
    """对一份数据做分诊，返回结构化报告。

    verdict ∈ {credit_raw, ieee_raw, credit_scored, ieee_scored, rejected, unknown}
    status  ∈ {ok, reject, unknown}
    """
    fp = fingerprint(df)
    cs = set(df.columns)
    missing_credit = [c for c in CREDIT_REQUIRED if c not in cs]
    missing_ieee = [c for c in IEEE_REQUIRED if c not in cs]
    missing_c_scored = [c for c in CREDIT_SCORED_REQUIRED if c not in cs]
    missing_i_scored = [c for c in IEEE_SCORED_REQUIRED if c not in cs]

    checks: list[dict] = []
    notes: list[str] = []

    # ---------- 1) 已打分文件：列少且带 prob ----------
    if not missing_i_scored and "TransactionID" in cs:
        checks.append(_chk("已打分结果列齐全", "含 prob/isFraud/hour 等复盘列", "齐全", True))
        return _report("ieee_scored", "ok", checks, notes, fp)
    if not missing_c_scored and "row_id" in cs:
        checks.append(_chk("已打分结果列齐全", "含 row_id/prob 等复盘列", "齐全", True))
        return _report("credit_scored", "ok", checks, notes, fp)

    # ---------- 2) IEEE 原始明细 ----------
    ieee_hits = len(IEEE_REQUIRED) - len(missing_ieee)
    if ieee_hits >= 4:
        checks.append(_chk("关键业务列", "TransactionID/DTT/Amt/ProductCD/card1",
                           f"命中 {ieee_hits}/{len(IEEE_REQUIRED)}"
                           + (f"，缺 {missing_ieee}" if missing_ieee else ""),
                           ieee_hits == len(IEEE_REQUIRED)))
        checks.append(_chk("字段规模", "> 100 列（异构特征）", f"{fp['n_cols']} 列",
                           fp["n_cols"] > 100))
        # 时间跨度只作参考：真实接入往往是"一天的批量"，不能拿 182 天当门槛
        span = fp.get("time_span_days", 0.0)
        checks.append(_chk("时间跨度（仅参考）", "整表 182 天；单批上传通常只有数天",
                           f"{span:.1f} 天", True))
        if checks[0]["ok"] and checks[1]["ok"]:
            return _report("ieee_raw", "ok", checks, notes, fp)
        notes.append("列名像 IEEE-CIS，但关键列或字段规模不符，请人工确认数据来源。")
        return _report("ieee_raw", "reject", checks, notes, fp)

    # ---------- 3) 信用卡原始明细（含伪装检测） ----------
    if not missing_credit:
        neg_ok = fp["v_neg_ratio"] > 0.20
        cont_ok = fp["v_int_ratio"] < 0.90
        time_ok = fp.get("time_max", 1e18) < 172_800
        checks.append(_chk("必需列齐全", "Time/Amount/V1–V28", "齐全", True))
        checks.append(_chk(
            "V1–V28 形态：含负值", "负值占比 > 20%（PCA 主成分有正有负）",
            f"{fp['v_neg_ratio']*100:.1f}%", neg_ok))
        checks.append(_chk(
            "V1–V28 形态：连续值", "整数占比 < 90%（IEEE 的 V* 是计数，几乎全整数）",
            f"{fp['v_int_ratio']*100:.1f}%", cont_ok))
        checks.append(_chk("Time 范围", "< 172,800 秒（数据集仅 48 小时）",
                           f"{fp.get('time_max', 0):,.0f} 秒", time_ok))

        if neg_ok and cont_ok and time_ok:
            return _report("credit_raw", "ok", checks, notes, fp)

        # 关键：列名对得上，但语义不对 —— 这是最危险的输入
        notes.append(
            "**列名能对上，但数值语义对不上**：V1–V28 几乎全为非负整数，这是 IEEE-CIS 的"
            "计数类 V* 特征，不是信用卡集的 PCA 主成分。若强行喂给信用卡模型，"
            "它不会报错，只会输出一批无意义的分数——这正是必须做语义校验、而不是按列名路由的原因。")
        if fp.get("time_max", 0) > 172_800:
            notes.append(
                f"另外 Time 最大值 {fp['time_max']:,.0f} 秒（约 {fp['time_max']/86400:.0f} 天），"
                "与信用卡集 48 小时的跨度不符。")
        return _report("rejected", "reject", checks, notes, fp)

    # ---------- 4) 都不像 ----------
    checks.append(_chk("必需列", "至少命中一套已知 schema",
                       f"信用卡缺 {len(missing_credit)} 列，IEEE 缺 {len(missing_ieee)} 列", False))
    notes.append("未匹配到已知 schema。请核对是否为原始明细（而非聚合结果），或补充列映射后再接入。")
    return _report("unknown", "unknown", checks, notes, fp)


def _report(verdict: str, status: str, checks, notes, fp) -> dict:
    info = SCHEMA_INFO.get(verdict, {
        "label": "未知来源", "model": "—", "can_score": False, "why": ""
    })
    return {
        "verdict": verdict,
        "status": status,
        "label": info["label"],
        "model": info["model"],
        "can_score": info["can_score"],
        "why": info["why"],
        "checks": checks,
        "notes": notes,
        "fingerprint": fp,
    }


# ---------------------------------------------------------------- 打分（仅信用卡路）
def build_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """与 run_models.py 完全一致的特征构造：V1–V28 + 金额对数 + 小时周期 + 夜间标记。"""
    X = df[V_CREDIT].astype(float).copy()
    amount = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    X["amount_log"] = np.log1p(amount.clip(lower=0))
    hour = (pd.to_numeric(df["Time"], errors="coerce").fillna(0) // 3600 % 24).astype(int)
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["is_night"] = hour.between(0, 6).astype(int)
    return X[["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V11", "V12",
              "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21", "V22", "V23",
              "V24", "V25", "V26", "V27", "V28",
              "amount_log", "hour_sin", "hour_cos", "is_night"]]
