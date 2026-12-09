# -*- coding: utf-8 -*-
"""鉴锋 · 首页：风险预警清单（P0）"""
import streamlit as st

from app_utils import (COLORS, MODEL_PROFILES, inject_css, brand_block, title_block,
                       kpi_row, load_scored, risk_level)

inject_css()
brand_block()
prof = MODEL_PROFILES["ieee"]
title_block("交易欺诈预警清单",
            f"面向风控分析师 · 时间切分测试集（IEEE-CIS，182 天）· {prof['model']}，"
            f"PR-AUC {prof['pr_auc']:.4f}，按欺诈风险排序")

df = load_scored()
df["level"] = df["prob"].apply(risk_level)

# 复核状态（演示用，仅保存在会话内）
if "review" not in st.session_state:
    st.session_state.review = {}

# ---------------- 侧边栏筛选 ----------------
st.sidebar.markdown("### 筛选条件")
prods = st.sidebar.multiselect("产品类型 ProductCD",
                               sorted(df["ProductCD"].unique()),
                               default=sorted(df["ProductCD"].unique()))
prob_cut = st.sidebar.slider("最低欺诈概率", 0.0, 1.0, 0.2, 0.01)
amin, amax = float(df["TransactionAmt"].min()), float(df["TransactionAmt"].quantile(0.99))
amt_range = st.sidebar.slider("金额范围（取 P99 封顶）", amin, amax, (amin, amax))
levels = st.sidebar.multiselect("风险等级", ["高", "中", "低"], default=["高", "中"])

f = df[(df["ProductCD"].isin(prods)) &
       (df["prob"] >= prob_cut) &
       (df["TransactionAmt"].between(amt_range[0], amt_range[1])) &
       (df["level"].isin(levels))].copy()
f = f.sort_values("prob", ascending=False).reset_index(drop=True)

# ---------------- KPI ----------------
sel_fraud = int(f["isFraud"].sum())
top100 = df.sort_values("prob", ascending=False).head(100)
prec100 = top100["isFraud"].mean()
kpi_row([
    ("筛选后待复核（笔）", f"{len(f):,}"),
    ("其中真实欺诈（笔）", f"{sel_fraud:,}", COLORS["high"]),
    ("筛选集欺诈率", f"{f['isFraud'].mean()*100:.2f}%" if len(f) else "—", COLORS["mid"]),
    ("Top100 复核精确率", f"{prec100*100:.0f}%", COLORS["low"]),
])

# ---------------- 主表 ----------------
st.markdown('<div class="section-head">可疑交易清单（按欺诈概率降序）</div>',
            unsafe_allow_html=True)

show = f[["TransactionID", "day", "hour", "ProductCD",
          "TransactionAmt", "prob", "level", "isFraud"]].rename(columns={
    "TransactionID": "交易号", "day": "第N天", "hour": "小时",
    "ProductCD": "产品", "TransactionAmt": "金额", "prob": "欺诈概率",
    "level": "风险", "isFraud": "真实标签"})
show["欺诈概率"] = show["欺诈概率"].round(4)
st.dataframe(show, use_container_width=True, height=380, hide_index=True)

st.download_button("导出当前清单 CSV",
                   f.to_csv(index=False).encode("utf-8-sig"),
                   file_name="鉴锋_预警清单.csv", use_container_width=True)

# 复核标记（演示）
st.markdown('<div class="section-head">复核标记（演示，会话内有效）</div>',
            unsafe_allow_html=True)
pick = st.selectbox("选择交易号", f["TransactionID"].tolist())
mark = st.radio("复核结论", ["待复核", "确认欺诈", "标记误报"], horizontal=True)
if st.button("保存标记"):
    st.session_state.review[pick] = mark
    st.success(f"交易 {pick} 已标记为：{mark}")
if st.session_state.review:
    st.caption("已标记：" + "；".join(f"{k} → {v}" for k, v in
               list(st.session_state.review.items())[:8]))

st.markdown(
    f'<div class="note">口径说明：本页全部为时间切分测试集结果，未使用随机交叉验证以避免信息泄漏；'
    f'模型为 {prof["model"]}（{prof["features"]}）。{prof["note"]} '
    f'成本参数（漏报 150 / 误报 5）为假设值，非真实机构数据。</div>',
    unsafe_allow_html=True)
