# -*- coding: utf-8 -*-
"""鉴锋 · 交易欺诈智能风控工作台（应用入口）
使用 st.navigation 自定义页面名称、顺序与图标，接管默认多页导航。
"""
import streamlit as st

st.set_page_config(page_title="鉴锋 · 交易欺诈智能风控工作台",
                   layout="wide")

pages = [
    st.Page("pages/0_预警清单.py", title="预警清单",
            icon=":material/flag:", default=True),
    st.Page("pages/1_单笔详情.py", title="单笔详情",
            icon=":material/manage_search:"),
    st.Page("pages/2_成本模拟器.py", title="成本模拟器",
            icon=":material/tune:"),
    st.Page("pages/3_分时段产品.py", title="分时段产品",
            icon=":material/grid_view:"),
    st.Page("pages/4_监控复盘.py", title="监控复盘",
            icon=":material/monitoring:"),
    st.Page("pages/5_数据接入分诊.py", title="数据接入分诊",
            icon=":material/upload_file:", url_path="triage"),
    st.Page("pages/6_信息完整度分层.py", title="信息完整度分层",
            icon=":material/layers:", url_path="segment"),
    st.Page("pages/7_智能问答.py", title="智能问答",
            icon=":material/chat:"),
]

st.navigation(pages, position="sidebar", expanded=True).run()
