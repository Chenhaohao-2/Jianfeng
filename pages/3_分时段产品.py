# -*- coding: utf-8 -*-
"""风控工作台 · 分时段 / 分产品欺诈看板（差异化）"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import COLORS, EXT, inject_css, brand_block, title_block

inject_css()
brand_block()
title_block("分时段 / 分产品欺诈看板",
            "182 天交易按小时、日度、产品类型聚合，定位高风险时段与高风险产品")

hourly = pd.read_csv(EXT / "hourly_fraud.csv")
daily = pd.read_csv(EXT / "daily_fraud.csv")
product = pd.read_csv(EXT / "product_fraud.csv")
cross = pd.read_csv(EXT / "product_hour_fraud.csv", index_col=0)

# 小时欺诈率
fig_h = go.Figure()
fig_h.add_trace(go.Bar(x=hourly["hour"], y=hourly["n"],
                       name="样本量", marker_color="#c9d6e8", opacity=.7))
fig_h.add_trace(go.Scatter(x=hourly["hour"], y=hourly["fraud_rate"] * 100,
                           name="欺诈率%", yaxis="y2",
                           line=dict(color=COLORS["high"], width=2.5)))
fig_h.update_layout(
    title="分时段欺诈率（早 7 点最高）",
    xaxis=dict(title="小时"), yaxis=dict(title="样本量"),
    yaxis2=dict(title="欺诈率%", overlaying="y", side="right", showgrid=False),
    legend=dict(orientation="h"), height=380)
st.plotly_chart(fig_h, use_container_width=True)

# 日度趋势
fig_d = go.Figure(go.Scatter(x=daily["day"], y=daily["fraud_rate"] * 100,
                             mode="lines", line=dict(color=COLORS["trust"]),
                             name="当日欺诈率"))
fig_d.add_hline(y=float(daily["fraud_rate"].mean() * 100),
                line_dash="dash", line_color="gray",
                annotation_text="全期均值")
fig_d.update_layout(title="日度欺诈率趋势（182 天）",
                    xaxis=dict(title="第 N 天"),
                    yaxis=dict(title="欺诈率%"), height=340)
st.plotly_chart(fig_d, use_container_width=True)

# 产品欺诈率
fig_p = go.Figure(go.Bar(x=product["ProductCD"], y=product["fraud_rate"] * 100,
                         marker_color=COLORS["trust"],
                         text=[f"n={int(n)}" for n in product["n"]],
                         textposition="outside"))
fig_p.update_layout(title="分产品欺诈率（C 类最高、W 类最低）",
                    xaxis=dict(title="ProductCD"),
                    yaxis=dict(title="欺诈率%"), height=340)
st.plotly_chart(fig_p, use_container_width=True)

# 产品×小时热力图
fig_c = go.Figure(go.Heatmap(z=cross.values * 100, x=list(cross.columns),
                             y=list(cross.index), colorscale="Reds",
                             colorbar=dict(title="欺诈率%")))
fig_c.update_layout(title="产品 × 小时 欺诈率热力图",
                    xaxis=dict(title="小时"), height=300)
st.plotly_chart(fig_c, use_container_width=True)

st.dataframe(product[["ProductCD", "n", "fraud", "fraud_rate", "amt_median"]]
             .rename(columns={"ProductCD": "产品", "n": "样本量",
                              "fraud": "欺诈数", "fraud_rate": "欺诈率",
                              "amt_median": "金额中位数"}),
             use_container_width=True, hide_index=True)
