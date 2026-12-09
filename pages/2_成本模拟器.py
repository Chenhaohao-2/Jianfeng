# -*- coding: utf-8 -*-
"""风控工作台 · 成本策略模拟器（差异化）"""
import numpy as np
import pandas as pd
import streamlit as st

from app_utils import COLORS, ROOT, EXT, inject_css, brand_block, title_block, kpi_row
from segment_core import best_operating_point

inject_css()
brand_block()
title_block("成本策略模拟器",
            "调整漏报 / 误报成本比，实时给出最优阈值与运营方案（风险偏好 → 阈值 → 工作量）")

# 测试集真实标签与概率
d = pd.read_csv(ROOT / "data/app/ieee_test_scored.csv")
y = d["isFraud"].values.astype(int)
score = d["prob"].values
n = len(y)
n_pos = int(y.sum())

C_FP = 5.0
ratio = st.slider("漏报 / 误报成本比（C_FN ÷ C_FP，固定 C_FP=5）",
                  10, 100, 30, step=5)
c_fn = C_FP * ratio

# 全切点精确搜索成本最优阈值（与「信息完整度分层」页同一套口径，非分位粗网格）
op = best_operating_point(y, score, c_fp=C_FP, c_fn=c_fn)
thr = op["thr"]
cost = op["cost"]
tp, fp = op["tp"], op["fp"]
fn = n_pos - tp
recall = op["recall"]
precision = op["precision"]
flag_rate = op["k"] / n if n else 0.0

kpi_row([
    ("最优阈值", f"{thr:.4f}"),
    ("欺诈召回", f"{recall*100:.1f}%", COLORS["high"]),
    ("报警精确率", f"{precision*100:.1f}%", COLORS["low"]),
    ("报警率（复核工作量）", f"{flag_rate*100:.1f}%", COLORS["mid"]),
    ("单笔期望成本", f"{cost:.4f}"),
])

# 全成本比曲线（来自已保存的扫描结果）
res = pd.read_csv(EXT / "cost_simulator.csv")
tab1, tab2 = st.tabs(["阈值 / 召回 / 报警率", "期望成本"])
tab1.line_chart(res.set_index("cost_ratio")[["recall", "flag_rate"]])
tab2.line_chart(res.set_index("cost_ratio")["exp_cost"], color=COLORS["high"])

st.markdown(
    '<div class="note">假设值提示：漏报 150 / 误报 5 为演示用假设成本，非真实机构数据；'
    '实际部署需按机构自身损失与人力成本标定。最优阈值在全部切点上精确搜索；'
    '成本比越高（越不能容忍漏报），阈值越低、召回越高，但复核工作量同步上升。</div>',
    unsafe_allow_html=True)
