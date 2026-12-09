# -*- coding: utf-8 -*-
"""鉴锋 · 信息完整度分层（B 方案）

同一批 IEEE-CIS 交易，按「有没有身份数据（identity）」切成两组：
- 有身份数据：能看到设备、浏览器、系统版本 → 模型能做的事多
- 无身份数据：只剩交易本身与聚合特征 → 模型能做的事少

这一页回答一个运营问题：**统一阈值对两组公平吗？该不该分开定策略？**
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import COLORS, DATA_APP, inject_css, brand_block, title_block, kpi_row
from segment_core import (best_operating_point, at_threshold, group_metrics,
                          pr_points, recall_review_curve, k_for_recall,
                          C_FP, C_FN)

inject_css()
brand_block()
title_block("信息完整度分层",
            "同一批交易，按「有没有身份数据」切开看：模型在两类数据上能做的事差多少")

SEG_NAME = {1: "有身份数据", 0: "无身份数据"}
SEG_COLOR = {1: COLORS["trust"], 0: COLORS["mid"]}


@st.cache_data(show_spinner=False)
def load_segmented() -> pd.DataFrame:
    scored = pd.read_csv(DATA_APP / "ieee_test_scored.csv")
    flag_path = DATA_APP / "ieee_identity_flag.csv"
    if flag_path.exists():
        flag = pd.read_csv(flag_path)
        df = scored.merge(flag, on="TransactionID", how="left")
    else:                                  # 兜底：没有清单就当作全部无身份数据
        df = scored.copy()
        df["has_id"] = 0
    df["has_id"] = df["has_id"].fillna(0).astype(int)
    return df


df = load_segmented()
g_has = df[df.has_id == 1]
g_no = df[df.has_id == 0]

m_all = group_metrics(df["isFraud"], df["prob"])
m_has = group_metrics(g_has["isFraud"], g_has["prob"])
m_no = group_metrics(g_no["isFraud"], g_no["prob"])
thr_global = m_all["best"]["thr"]          # 全表成本最优阈值，作为「统一阈值」的默认值

# ---------------------------------------------------------------- 概览
kpi_row([
    ("测试交易", f"{m_all['n']:,}", COLORS["ink"]),
    ("有身份数据占比", f"{g_has.shape[0]/m_all['n']*100:.1f}%", COLORS["trust"]),
    ("有身份组欺诈率", f"{m_has['prevalence']*100:.2f}%", COLORS["high"]),
    ("无身份组欺诈率", f"{m_no['prevalence']*100:.2f}%", COLORS["mid"]),
])

st.markdown(
    f'<div class="note" style="margin-top:10px">'
    f'<b>为什么按这个维度分？</b>身份数据（设备、浏览器、系统版本）只有 '
    f'{g_has.shape[0]/m_all["n"]*100:.0f}% 的交易带得出来。它是"信息完整度"，不是"数据集 ID"——'
    f'生产里同一套系统每天都会同时收到这两类交易，运营必须分别定标准。</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- 分组指标
st.markdown('<div class="section-head">① 分组指标（同一套模型分数，按组分别统计）</div>',
            unsafe_allow_html=True)

rows = []
for name, m in (("全部", m_all), (SEG_NAME[1], m_has), (SEG_NAME[0], m_no)):
    rows.append({
        "组": name,
        "笔数": f"{m['n']:,}",
        "欺诈数": f"{m['fraud']:,}",
        "欺诈率": f"{m['prevalence']*100:.2f}%",
        "PR-AUC": f"{m['pr_auc']:.4f}",
        "lift（PR-AUC÷欺诈率）": f"{m['lift']:.2f}×",
        "ROC-AUC": f"{m['roc_auc']:.4f}",
        "Top100 精确率": f"{m['top100_precision']*100:.1f}%",
        "Top500 精确率": f"{m['top500_precision']*100:.1f}%",
        "最优阈值": f"{m['best']['thr']:.4f}",
        "最优捕获率": f"{m['best']['recall']*100:.1f}%",
        "成本/笔": f"{m['best']['cost']:.4f}",
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown(
    '<div class="note" style="border-color:%s">'
    '<b>读数纪律：PR-AUC 不能跨组直接比。</b>PR-AUC 的基线就是该组的欺诈率，'
    '有身份组欺诈率 9.56%%、无身份组只有 1.99%%，前者的 PR-AUC 天生更高。<br>'
    '要判断"模型在这组上到底行不行"，看 <b>lift = PR-AUC ÷ 欺诈率</b>：'
    '有身份 7.94×、无身份 11.83× —— <b>相对排序能力反而是无身份组更强</b>，'
    '但它的绝对可用性差（Top500 精确率 97.6%% vs 55.6%%）。'
    '两个说法都要说，只说一个会误导。</div>' % COLORS["mid"],
    unsafe_allow_html=True)

# ---------------------------------------------------------------- 图：PR 曲线 + 成本
c1, c2 = st.columns([1.1, 1], gap="large")


def base_layout(fig, h=320, title=""):
    fig.update_layout(
        template="plotly_white", height=h, margin=dict(l=12, r=12, t=36, b=10),
        font=dict(family="Segoe UI, Microsoft YaHei", size=12, color=COLORS["text"]),
        title=dict(text=title, font=dict(size=14, color=COLORS["ink"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        plot_bgcolor="#fff")
    fig.update_xaxes(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6")
    fig.update_yaxes(gridcolor="#EDF1F6", zerolinecolor="#EDF1F6")
    return fig


with c1:
    fig = go.Figure()
    for seg, m in ((1, m_has), (0, m_no)):
        rec, prec = pr_points(df.loc[df.has_id == seg, "isFraud"],
                              df.loc[df.has_id == seg, "prob"])
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{SEG_NAME[seg]}（AP={m['pr_auc']:.3f}）",
                                 line=dict(color=SEG_COLOR[seg], width=2)))
        fig.add_hline(y=m["prevalence"], line=dict(color=SEG_COLOR[seg], width=1, dash="dot"),
                      opacity=.6)
    fig.update_layout(xaxis_title="召回率 Recall", yaxis_title="精确率 Precision")
    st.markdown('<div class="section-head">② 两组的 PR 曲线（虚线＝各自基线）</div>',
                unsafe_allow_html=True)
    st.plotly_chart(base_layout(fig, 330), use_container_width=True)

with c2:
    # 捕获率—复核率曲线：两个轴都按组内归一，可直接跨组比较
    fig2 = go.Figure()
    marks = {}
    for seg, m in ((1, m_has), (0, m_no)):
        y_seg = df.loc[df.has_id == seg, "isFraud"]
        p_seg = df.loc[df.has_id == seg, "prob"]
        rr, rc = recall_review_curve(y_seg, p_seg)
        fig2.add_trace(go.Scatter(x=rr, y=rc, mode="lines", name=SEG_NAME[seg],
                                  line=dict(color=SEG_COLOR[seg], width=2),
                                  hovertemplate="复核率 %{x:.1%}<br>捕获率 %{y:.1%}<extra></extra>"))
        k80 = k_for_recall(y_seg, p_seg, 0.8)
        rr80 = k80 / len(y_seg)
        marks[seg] = (k80, rr80)
        fig2.add_vline(x=rr80, line=dict(color=SEG_COLOR[seg], width=1, dash="dash"))
        fig2.add_annotation(x=rr80, y=1.0, text=f"{SEG_NAME[seg]} {rr80*100:.1f}%",
                            showarrow=False, yanchor="bottom",
                            xanchor="right" if seg == 1 else "left",
                            font=dict(size=11, color=SEG_COLOR[seg]))
    fig2.add_hline(y=0.8, line=dict(color=COLORS["muted"], width=1, dash="dot"))
    fig2.update_layout(xaxis_title="复核率（该组需人工复核的比例）",
                       yaxis_title="组内累计捕获率")
    fig2.update_xaxes(tickformat=".0%")
    fig2.update_yaxes(tickformat=".0%", range=[0, 1.02])
    st.markdown('<div class="section-head">③ 达到同样捕获率，两组各要付多少复核</div>',
                unsafe_allow_html=True)
    st.plotly_chart(base_layout(fig2, 330), use_container_width=True)
    st.caption(
        f"要抓到组内 80% 的欺诈：有身份组只需复核 **{marks[1][0]:,} 笔（{marks[1][1]*100:.1f}%）**，"
        f"无身份组要复核 **{marks[0][0]:,} 笔（{marks[0][1]*100:.1f}%）**。"
        f"同样的目标，后者的工作量是前者的 {marks[0][1]/marks[1][1]:.1f} 倍。"
    )

# ---------------------------------------------------------------- 交互：统一阈值
st.markdown('<div class="section-head">④ 「今天只允许一个阈值」会发生什么</div>',
            unsafe_allow_html=True)

thr = st.slider("统一决策阈值（概率 ≥ 阈值即报警）", 0.0, 1.0, float(round(thr_global, 3)),
                step=0.01, format="%.3f")

u_has = at_threshold(g_has["isFraud"], g_has["prob"], thr)
u_no = at_threshold(g_no["isFraud"], g_no["prob"], thr)

c3, c4 = st.columns([1, 1], gap="large")
with c3:
    st.markdown(f"**{SEG_NAME[1]}**（{m_has['n']:,} 笔，欺诈 {m_has['fraud']:,}）")
    st.markdown(
        f"""
| 指标 | 当前阈值 | 该组最优阈值 {m_has['best']['thr']:.3f} |
|---|---|---|
| 捕获率 | {u_has['recall']*100:.1f}% | {m_has['best']['recall']*100:.1f}% |
| 精确率 | {u_has['precision']*100:.1f}% | {m_has['best']['precision']*100:.1f}% |
| 报警笔数 | {u_has['flag']:,} | {m_has['best']['k']:,} |
| 成本/笔 | {u_has['cost_per']:.4f} | {m_has['best']['cost']:.4f} |
        """
    )
with c4:
    st.markdown(f"**{SEG_NAME[0]}**（{m_no['n']:,} 笔，欺诈 {m_no['fraud']:,}）")
    st.markdown(
        f"""
| 指标 | 当前阈值 | 该组最优阈值 {m_no['best']['thr']:.3f} |
|---|---|---|
| 捕获率 | {u_no['recall']*100:.1f}% | {m_no['best']['recall']*100:.1f}% |
| 精确率 | {u_no['precision']*100:.1f}% | {m_no['best']['precision']*100:.1f}% |
| 报警笔数 | {u_no['flag']:,} | {m_no['best']['k']:,} |
| 成本/笔 | {u_no['cost_per']:.4f} | {m_no['best']['cost']:.4f} |
        """
    )

gap = (u_has["recall"] - u_no["recall"]) * 100
st.markdown(
    f'<div class="note">同一个阈值 {thr:.3f} 下，两组捕获率相差 <b>{abs(gap):.1f} 个百分点</b>'
    f'（{u_has["recall"]*100:.1f}% vs {u_no["recall"]*100:.1f}%）。'
    f'有身份组被"抓得更全"，无身份组被系统性放过——这不是模型偏心，'
    f'是<b>信息量不同</b>：面板上看不到设备指纹，模型就没有判断依据。</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- 结论
cost_grouped = (m_has["best"]["cost"] * m_has["n"] + m_no["best"]["cost"] * m_no["n"]) / m_all["n"]
save_pct = (1 - cost_grouped / m_all["best"]["cost"]) * 100

st.markdown('<div class="section-head">⑤ 结论</div>', unsafe_allow_html=True)
st.markdown(
    f"""
**1. 分组不是为了"换个模型"，而是为了"定量说法"。**
两组用的是同一个模型、同一份分数。切开的收益是：知道模型在 80% 的交易上偏弱、
在 19% 的交易上很强，从而把"复核人力"和"自动拦截额度"按组分配。

**2. 分群阈值的收益是有限的：成本 {m_all['best']['cost']:.4f} → {cost_grouped:.4f} 元/笔，
只降 {save_pct:.2f}%。** 这个数字要如实说——分群的价值主要在**诊断和运营口径**，
不在"涨点"。任何声称"分群能大幅提升 PR-AUC"的说法，都要先检查是不是把
PR-AUC 跨组比了（见上面的读数纪律）。

**3. 真正该问的问题变了。**
不是"用哪个模型"，而是"**在信息不全的那 80% 上，我们愿不愿意放宽拦截标准？**"
有身份组最优阈值 {m_has['best']['thr']:.3f}（更激进，捕获 {m_has['best']['recall']*100:.0f}%），
无身份组 {m_no['best']['thr']:.3f}（更保守，捕获 {m_no['best']['recall']*100:.0f}%）——
**同一份模型分数，两种风险偏好**，这才是"分层运营"的真实含义。
    """
)

st.markdown(
    f'<div class="note">口径说明：① 本页分数来自前端接入的 LightGBM 409 特征增强版'
    f'（整表 PR-AUC {m_all["pr_auc"]:.4f}，时间切分测试集）；'
    f'② 成本参数（漏报 {C_FN:.0f} / 误报 {C_FP:.0f}）为假设值；'
    f'③ 全部为时间切分测试集，未使用随机交叉验证。</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- 附：为什么不做「识别数据集」分类器
with st.expander("附：为什么这一页不做「识别数据集→选模型」的分类器？", expanded=False):
    st.markdown("""
这是组内提过的一个想法：训练一个分类器判断"这笔交易属于哪个数据集"，再路由到对应模型。
实测后我们改成了现在这个做法，原因有三条：

1. **那个分类太容易，没有信息量。** 只用业务可得字段（小时、金额对数、是否整额）
   就能把两个数据集分开，交叉验证 AUC 0.9612、准确率 89.7%；加上 schema 信息准确率 100%。
   它学到的只是两边的取数习惯（金额中位数 20 vs 68），换一家银行立刻失效。

2. **路由不改变任何一个分数。** 两个数据集本来就各用各的模型，加一个路由器，
   最终风险分一个都不会变——它替代的只是一个两选项下拉框。

3. **按"业务分群"硬分流反而会掉点。** 用"C 产品 & 7–8 点"造规则占住预算，
   固定 500 笔复核时精确率从 97.6% 掉到 75.8%：模型已经把这些标签化交易排在前面，
   规则插队只会挤掉模型本该选的欺诈。

**结论**：路由是确定性的工程问题（见「数据接入分诊」页，用规则 + 语义校验解决），
而"分工"真正有价值的形式是**按信息可得性分层定策略**——也就是本页。
""")
