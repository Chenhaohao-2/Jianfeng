# -*- coding: utf-8 -*-
"""鉴锋 · 模型监控与复盘（交互式，P2）
基于两个数据集的带分数结果，阈值可实时调节：
KPI / 混淆矩阵 / PR 曲线 / Top-K 复核效率 / 概率分布 / 时间维度预测对照
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve)

from app_utils import (COLORS, MODEL_PROFILES, DATA_APP, inject_css, brand_block,
                       title_block, kpi_row)

inject_css()
brand_block()
title_block("模型监控与复盘",
            "阈值可实时调节，所有指标与图表即时重算（时间切分口径，含 IEEE-CIS 与信用卡集）")


@st.cache_data(show_spinner=False)
def load_both():
    ieee = pd.read_csv(DATA_APP / "ieee_test_scored.csv")
    credit = pd.read_csv(DATA_APP / "creditcard_test_scored.csv")
    return ieee, credit


ieee, credit = load_both()

# ---------------- 数据集选择 ----------------
choice = st.radio("选择数据集", ["IEEE-CIS（182 天，欺诈率 3.50%）",
                              "信用卡（48 小时，欺诈率 0.13%）"], horizontal=True)
if choice.startswith("IEEE"):
    # 默认阈值取新模型成本最优精确搜索值 0.0233（C_FN=150 / C_FP=5，测试集）
    d, time_col, thr_default, thr_max = ieee, "day", 0.0233, 1.0
    time_label = "按交易日（第 N 天）"
    prof = MODEL_PROFILES["ieee"]
else:
    # 信用卡默认阈值取成本最优精确搜索值 0.1117（C_FN=150 / C_FP=5，测试集）
    d, time_col, thr_default, thr_max = credit, "hour", 0.1117, 0.5
    time_label = "按小时（一天内）"
    prof = MODEL_PROFILES["credit"]

st.caption(f"当前模型：{prof['model']}　|　时间切分 PR-AUC {prof['pr_auc']:.4f}"
           f"（ROC-AUC {prof['roc_auc']:.4f}）")

y = d["isFraud"].values.astype(int)
p = d["prob"].values
n = len(d)

thr = st.slider("决策阈值（概率 ≥ 阈值即报警）", 0.0, thr_max, thr_default,
                step=round(thr_max / 200, 4), format="%.4f")

# ---------------- 实时 KPI ----------------
pred = p >= thr
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
prec = tp / max(tp + fp, 1)
rec = tp / max(tp + fn, 1)
f1 = 2 * prec * rec / max(prec + rec, 1e-9)
flag_rate = (tp + fp) / n
kpi_row([
    ("召回率（捕获欺诈）", f"{rec*100:.1f}%", COLORS["high"]),
    ("精确率（报警命中）", f"{prec*100:.1f}%", COLORS["trust"]),
    ("F1 分数", f"{f1:.3f}", COLORS["low"]),
    ("报警率（复核工作量）", f"{flag_rate*100:.1f}%", COLORS["mid"]),
])

# ---------------- 公共 plotly 样式 ----------------
def base_layout(fig, h=320):
    fig.update_layout(
        template="plotly_white", height=h, margin=dict(l=12, r=12, t=34, b=10),
        font=dict(family="Segoe UI, Microsoft YaHei", size=12, color=COLORS["text"]),
        title_font=dict(size=14, color=COLORS["ink"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(font_size=12), plot_bgcolor="#fff",
    )
    fig.update_xaxes(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6")
    fig.update_yaxes(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6")
    return fig


# ---------------- 混淆矩阵（随阈值） ----------------
c1, c2 = st.columns([1, 1.15])
cm = go.Figure(go.Heatmap(
    z=[[tn, fp], [fn, tp]],
    x=[ "预测正常", "预测报警"], y=["真实正常", "真实欺诈"],
    text=[[str(tn), str(fp)], [str(fn), str(tp)]], texttemplate="%{text}",
    colorscale=[[0, "#EAF2FA"], [1, COLORS["trust"]]], showscale=False,
    hovertemplate="%{y} · %{x}<br>%{text} 笔<extra></extra>"))
cm.update_traces(textfont=dict(size=15, color=COLORS["ink"]))
c1.markdown('<div class="section-head" style="margin-top:14px">混淆矩阵</div>',
            unsafe_allow_html=True)
c1.plotly_chart(base_layout(cm, 300), use_container_width=True)

# ---------------- PR 曲线 ----------------
pr_curve_prec, pr_curve_rec, pr_thr = precision_recall_curve(y, p)
pr_auc = auc(pr_curve_rec, pr_curve_prec)
prfig = go.Figure()
prfig.add_trace(go.Scatter(x=pr_curve_rec, y=pr_curve_prec, mode="lines",
                           name=f"PR 曲线（AUC={pr_auc:.3f}）",
                           line=dict(color=COLORS["trust"], width=2)))
prfig.add_trace(go.Scatter(x=[rec], y=[prec], mode="markers",
                           name="当前阈值点", marker=dict(size=11, color=COLORS["high"])))
prfig.update_layout(xaxis_title="召回率 Recall", yaxis_title="精确率 Precision")
c2.markdown('<div class="section-head" style="margin-top:14px">精确率—召回率曲线</div>',
            unsafe_allow_html=True)
c2.plotly_chart(base_layout(prfig, 300), use_container_width=True)

# ---------------- Top-K 复核效率 ----------------
ks = np.unique(np.round(np.geomspace(100, min(20000, n), 24)).astype(int))
order = np.argsort(p)[::-1]
y_sorted = y[order]
cum_tp = np.cumsum(y_sorted)
topk_recall = cum_tp[ks - 1] / max(y.sum(), 1)
topk_prec = cum_tp[ks - 1] / ks
tk = go.Figure()
tk.add_trace(go.Scatter(x=ks, y=topk_recall, mode="lines+markers", name="累积召回率",
                        line=dict(color=COLORS["high"], width=2)))
tk.add_trace(go.Scatter(x=ks, y=topk_prec, mode="lines+markers", name="Top-K 精确率",
                        line=dict(color=COLORS["trust"], width=2)))
tk.update_layout(xaxis_title="复核前 K 笔（按概率排序）", yaxis_title="比例")
st.markdown('<div class="section-head">Top-K 复核效率曲线</div>', unsafe_allow_html=True)
st.plotly_chart(base_layout(tk, 320), use_container_width=True)

# ---------------- 概率分布 ----------------
hist = go.Figure()
bins = np.linspace(0, p.max() + 1e-6, 60)
hist.add_trace(go.Histogram(x=p[y == 0], xbins=dict(start=0, end=p.max(), size=p.max()/60),
                            name="正常交易", marker_color="#9FB9D6", opacity=.85))
hist.add_trace(go.Histogram(x=p[y == 1], xbins=dict(start=0, end=p.max(), size=p.max()/60),
                            name="真实欺诈", marker_color=COLORS["high"], opacity=.85))
hist.update_layout(barmode="overlay", yaxis_title="交易笔数", xaxis_title="模型输出概率")
hist.update_yaxes(type="log")
st.markdown('<div class="section-head">欺诈概率分布（纵轴对数刻度）</div>',
            unsafe_allow_html=True)
st.plotly_chart(base_layout(hist, 300), use_container_width=True)

# ---------------- 时间维度：实际 vs 预测 ----------------
g = d.groupby(time_col)
ts = pd.DataFrame({
    "实际欺诈率": g["isFraud"].mean(),
    "预测报警率": g["prob"].apply(lambda s: (s >= thr).mean()),
}).reset_index()
tsfig = go.Figure()
tsfig.add_trace(go.Scatter(x=ts[time_col], y=ts["实际欺诈率"], mode="lines",
                           name="实际欺诈率", line=dict(color=COLORS["high"], width=2)))
tsfig.add_trace(go.Scatter(x=ts[time_col], y=ts["预测报警率"], mode="lines",
                           name="预测报警率（随阈值）", line=dict(color=COLORS["trust"], width=2)))
tsfig.update_layout(xaxis_title=time_label, yaxis_title="比例")
st.markdown(f'<div class="section-head">{time_label}：实际欺诈率 vs 预测报警率</div>',
            unsafe_allow_html=True)
st.plotly_chart(base_layout(tsfig, 320), use_container_width=True)

st.markdown(
    f'<div class="note">严谨性说明：以上均为时间切分结果，图表随阈值即时重算。当前为 {prof["model"]}。'
    f'随机交叉验证会因同一用户/卡号跨训练测试集而高估效果（信用卡 +4.8pt、IEEE +21.8pt），'
    f'仅作泄漏对照，不作为对外成绩；成本参数（漏报 150 / 误报 5）为假设值。</div>',
    unsafe_allow_html=True)
