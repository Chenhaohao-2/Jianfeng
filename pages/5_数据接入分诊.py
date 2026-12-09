# -*- coding: utf-8 -*-
"""鉴锋 · 数据接入分诊（A 方案）

定位：生产里数据接入的第一道关卡 —— 判断「这份数据属于哪套 schema、能不能打分、
该交给哪个模型」。用**规则 + 语义校验**实现，不是训练一个分类模型。
（为什么不用分类模型，见页面底部「设计说明」。）
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import (COLORS, inject_css, brand_block, title_block, kpi_row)
from triage_core import diagnose, build_credit_features

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "demo_samples"
MODEL_PATH = ROOT / "outputs/fraud/models/fraud_best.pkl"

inject_css()
brand_block()
title_block("数据接入分诊",
            "接入一份数据 → 判定属于哪套 schema → 决定交给哪个模型。规则校验，不是分类模型")

STATUS_STYLE = {
    "ok": (COLORS["low"], "接入通过", "low_bg"),
    "reject": (COLORS["high"], "拒绝路由", "high_bg"),
    "unknown": (COLORS["mid"], "无法判定", "mid_bg"),
}


# ---------------------------------------------------------------- 状态管理
def _set_df(df: pd.DataFrame, name: str):
    st.session_state["triage_df"] = df
    st.session_state["triage_name"] = name


if "triage_df" not in st.session_state:
    st.session_state["triage_df"] = None
    st.session_state["triage_name"] = ""


@st.cache_data(show_spinner=False)
def load_sample(path: str, nrows=None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows)


@st.cache_resource(show_spinner=False)
def load_model():
    import joblib
    m = joblib.load(MODEL_PATH)
    if hasattr(m, "n_jobs"):
        m.n_jobs = 1
    return m


# ---------------------------------------------------------------- 接入区
st.markdown('<div class="section-head">① 接入数据</div>', unsafe_allow_html=True)
c_left, c_right = st.columns([1, 1], gap="large")

with c_left:
    up = st.file_uploader("上传一份 CSV（原始明细或已打分结果均可）", type=["csv"], key="triage_up")
    if up is not None and st.session_state["triage_name"] != up.name:
        try:
            _set_df(pd.read_csv(up), up.name)
        except Exception as exc:                      # noqa: BLE001
            st.error(f"读取失败：{exc}")

with c_right:
    st.markdown("**或用内置样例快速试**")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("信用卡样例", use_container_width=True):
            _set_df(load_sample(str(SAMPLES / "credit_sample.csv")),
                    "信用卡样例（内置，15000 笔）")
    with c2:
        if st.button("IEEE 样例", use_container_width=True):
            _set_df(load_sample(str(SAMPLES / "ieee_sample.csv")),
                    "IEEE 样例（内置，394 列）")
    with c3:
        if st.button("对抗样例", use_container_width=True,
                     help="把 IEEE 的列名改成信用卡的列名，测试系统会不会被蒙过去"):
            adv = load_sample(str(SAMPLES / "ieee_sample.csv")).rename(
                columns={"TransactionDT": "Time", "TransactionAmt": "Amount"})
            _set_df(adv, "对抗样例（内置）")

df = st.session_state["triage_df"]
name = st.session_state["triage_name"]

if df is None:
    # 首次进入默认载入信用卡样例：让页面一打开就是完整流程，不用先点按钮
    _set_df(load_sample(str(SAMPLES / "credit_sample.csv")),
            "信用卡样例（内置）")
    df, name = st.session_state["triage_df"], st.session_state["triage_name"]
    st.caption("已默认载入内置信用卡样例。可直接上传自己的 CSV 替换，或点上面的样例按钮切换。")

# ---------------------------------------------------------------- ② 判定结果
report = diagnose(df)
color, verdict_text, tint = STATUS_STYLE[report["status"]]

st.markdown('<div class="section-head">② 识别结果</div>', unsafe_allow_html=True)


def _short(s: str, n: int = 18) -> str:
    return s if len(s) <= n else s[:n] + "…"


SHORT_LABEL = {
    "credit_raw": "信用卡·原始", "ieee_raw": "IEEE·原始",
    "credit_scored": "信用卡·已打分", "ieee_scored": "IEEE·已打分",
    "rejected": "可疑/非兼容", "unknown": "未识别",
}
kpi_row([
    ("数据来源", _short(name), COLORS["trust"]),
    ("判定", verdict_text, color),
    ("目标 schema", SHORT_LABEL.get(report["verdict"], "—"), COLORS["ink"]),
    ("检查项通过", f"{sum(c['ok'] for c in report['checks'])}/{len(report['checks'])}", COLORS["ink"]),
])

st.markdown(
    f'<div class="note" style="margin-top:10px">数据概况：{len(df):,} 行 × {df.shape[1]} 列'
    + (f'；V1–V28 负值占比 {report["fingerprint"].get("v_neg_ratio", 0)*100:.1f}%'
       f'、整数占比 {report["fingerprint"].get("v_int_ratio", 0)*100:.1f}%'
       if "v_neg_ratio" in report["fingerprint"] else "")
    + '</div>', unsafe_allow_html=True)

# 证据链
st.markdown('<div class="section-head">③ 判定依据（逐条可核）</div>', unsafe_allow_html=True)
rows = []
for c in report["checks"]:
    rows.append({
        "检查项": c["name"],
        "期望": c["expect"],
        "实测": c["actual"],
        "结论": "✅ 通过" if c["ok"] else "❌ 不通过",
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

for note in report["notes"]:
    kind = "high" if report["status"] != "ok" else "trust"
    # note 是写进 HTML 容器的，markdown 的 **加粗** 不会被解析，这里转成 <b>
    note_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", note)
    st.markdown(
        f'<div class="note" style="border-color:{COLORS[kind]};color:{COLORS["text"]}">'
        f'{note_html}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- ④ 路由与打分
st.markdown('<div class="section-head">④ 路由结果</div>', unsafe_allow_html=True)

if report["status"] != "ok":
    st.markdown(
        f'<div class="note" style="border-color:{COLORS["high"]};background:{COLORS["high_bg"]}">'
        '这份数据<b>不会进入任何模型</b>。宁可拒绝，也不要静默喂错——'
        '喂错模型的结果是"看起来正常的错误分数"，比报错危险得多。</div>',
        unsafe_allow_html=True)
    st.stop()

if not report["can_score"]:
    st.markdown(
        f'<div class="note">已识别为 <b>{report["label"]}</b>，路由到 <b>{report["model"]}</b>。<br>'
        f'{report["why"]}</div>', unsafe_allow_html=True)
    if report["verdict"] == "ieee_raw":
        st.caption("→ 若要看打分结果，请用离线管线产出的带分数据（data/app/ieee_test_scored.csv），"
                   "或到「监控复盘」页查看已有结果。")
    st.stop()

# ---- 信用卡原始明细：现场打分 ----
st.markdown(
    f'<div class="note" style="background:{COLORS["low_bg"]};border-color:{COLORS["low"]}">'
    f'已识别为 <b>{report["label"]}</b>，路由到 <b>{report["model"]}</b>。<br>'
    f'{report["why"]}。下面直接跑一遍，验证这条链路真的通。</div>',
    unsafe_allow_html=True)

with st.spinner("构造特征并打分…"):
    X = build_credit_features(df)
    model = load_model()
    prob = model.predict_proba(X)[:, 1]

df_scored = df.copy()
df_scored["风险分"] = prob
order = np.argsort(-prob)[:10]

kpi_row([
    ("打分笔数", f"{len(prob):,}", COLORS["ink"]),
    ("最高风险分", f"{prob.max():.5f}", COLORS["high"]),
    ("≥0.5 的笔数", f"{int((prob >= 0.5).sum()):,}", COLORS["mid"]),
    ("≥0.05 的笔数", f"{int((prob >= 0.05).sum()):,}", COLORS["trust"]),
])

st.markdown('<div class="section-head">Top-10 高风险交易</div>', unsafe_allow_html=True)
show = pd.DataFrame({
    "行号": order,
    "Time（秒）": df_scored.iloc[order]["Time"].round(0).astype(int).values,
    "金额": df_scored.iloc[order]["Amount"].round(2).values,
    "风险分": np.round(prob[order], 5),
})
st.dataframe(show, use_container_width=True, hide_index=True)

# 若样例带标签，顺带给出"这批数据里的命中情况"
if "Class" in df.columns:
    y = df["Class"].to_numpy().astype(int)
    n_fraud = int(y.sum())
    caught = int(y[order][:len(show)].sum())
    thr = 0.5
    hit = prob >= thr
    tp = int((hit & (y == 1)).sum())
    fp = int((hit & (y == 0)).sum())
    st.markdown(
        f'<div class="note">这份样例自带 <code>Class</code> 标签（{n_fraud} 笔真实欺诈），'
        f'所以能顺手核对：Top-10 里命中 <b>{caught}</b> 笔；'
        f'阈值 0.5 时报警 <b>{tp + fp}</b> 笔（其中欺诈 {tp}、误伤 {fp}），'
        f'捕获 {tp}/{n_fraud}。<br>'
        f'<b>注意</b>：样例远小于全集，这里的数字只用于验证链路，'
        f'<b>不代表模型成绩</b>；模型成绩以报告（PR-AUC 0.8214）为准。</div>',
        unsafe_allow_html=True)

# 分布图：风险分是极端长尾，用分档柱状图比直方图好读
bounds = [1e-4, 1e-3, 1e-2, 0.05, 0.5]
labels = ["<1e-4（≈0）", "1e-4~1e-3", "1e-3~0.01", "0.01~0.05", "0.05~0.5", "≥0.5"]
idx_bin = np.digitize(prob, bounds)
counts = [int((idx_bin == i).sum()) for i in range(len(labels))]
colors = [COLORS["low"], COLORS["trust"], COLORS["trust"],
          COLORS["mid"], COLORS["high"], COLORS["high"]]

fig = go.Figure(go.Bar(x=labels, y=counts, marker_color=colors,
                       text=[f"{c:,}" for c in counts], textposition="outside"))
fig.update_layout(template="plotly_white", height=300,
                  margin=dict(l=12, r=12, t=30, b=10),
                  title="风险分布（按分数分档）",
                  title_font=dict(size=14, color=COLORS["ink"]),
                  font=dict(family="Segoe UI, Microsoft YaHei", size=12),
                  xaxis_title="风险分区间", yaxis_title="交易笔数", plot_bgcolor="#fff",
                  yaxis=dict(type="log"))
fig.update_yaxes(gridcolor="#EDF1F6")
st.plotly_chart(fig, use_container_width=True)
st.caption("纵轴对数刻度：绝大多数交易分数贴近 0，这正是极不平衡场景的常态。")

# ---------------------------------------------------------------- 设计说明
st.markdown('<div class="section-head">设计说明：为什么用规则，而不是训练一个「识别分类器」</div>',
            unsafe_allow_html=True)
with st.expander("展开看三条实测理由", expanded=False):
    st.markdown("""
**1. 这个"识别"太容易，容易到没有信息量。**
只用业务上真实可得的字段（小时、金额对数、是否整额、金额小数部分）做交叉验证，
就能把两个数据集分开：**AUC 0.9612、准确率 89.7%**；若再加上 schema 信息
（有没有 ProductCD 列），准确率直接 100%。它学到的其实是"取数习惯"——
信用卡集金额中位数 20、整额率 23.7%；IEEE 是 68、49.8%。换一家银行，这个分类器立刻失效。

**2. 正确性路径不该用概率模型。**
分类器做到 99.7% 准确，就意味着 0.3% 的数据被静默送进错误的模型。
规则可以做到 100% 确定，而且失败时能说清"缺哪一列、哪一项不符"。

**3. 真正的坑是"同名不同义"。**
两个数据集都有 V1–V28，但信用卡集是 PCA 主成分（连续、大量负值），
IEEE 的 V* 是计数类特征（非负整数）。**只比列名，会把 IEEE 数据"合法地"
送进信用卡模型——不报错，只出错分。**点上面的「对抗样例」就是这个场景：
列名全对得上，但 V 列 100% 是整数、0% 负值，系统按语义拒绝路由。
""")
    st.markdown(
        '<div class="note">结论：路由本身是<b>确定性工程问题</b>，不是建模问题。'
        '把"分工"做成模型，只在路由规则本身无法穷举、且错误代价可接受时才划算。</div>',
        unsafe_allow_html=True)
