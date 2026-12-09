# -*- coding: utf-8 -*-
"""风控工作台 · 公共工具与样式
集中管理路径、配色、数据加载、风险等级判定与自定义 CSS
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_APP = ROOT / "data/app"
EXT = ROOT / "outputs/fraud/extensions"
FIG = ROOT / "outputs/fraud/figures"
IEEE_FIG = ROOT / "outputs/fraud/ieee/figures"

# ---------- 前端实际加载的模型画像 ----------
# 注意：横评中的 XGBoost / CatBoost / BalancedRF / RUSBoost / Stacking / Blend /
# LogisticRegression / IsolationForest 等仅用于对比，未接入本前端，不要在界面标注为上线模型。
MODEL_PROFILES = {
    "ieee": {
        "model": "LightGBM（409 特征增强版）",
        "pr_auc": 0.5957,
        "roc_auc": 0.9220,
        "features": "409 维：原始 C/D/M/V/id 列 + 频率编码、群体/UID 聚合、历史窗口、目标编码工程特征",
        "note": "本前端 IEEE 分数均为该 409 特征增强版口径（时间切分测试集）；横评中的其他模型仅作对照，未接入。",
    },
    "credit": {
        "model": "RandomForest（250 棵 / 深度 20 / balanced_subsample）",
        "pr_auc": 0.8214,
        "roc_auc": 0.9695,
        "features": "32 维：V1–V28 + 金额对数 + 小时正弦/余弦 + 夜间标记",
        "note": "前端唯一加载的信用卡模型；其余信用卡 LGBM/XGB 等仅在横评表中对比。",
    },
}

# ---------- 风险分档阈值 ----------
# 跨数据集分数分布不同（IEEE 偏右、信用卡长尾极重），中档取 0.2，
# 避免把 0.05–0.2 段的低质长尾交易一并判为中风险。
RISK_HIGH = 0.5
RISK_MID = 0.2

# 设计 token
COLORS = {
    "ink": "#16324F",        # 主深蓝
    "trust": "#2F6FB0",      # 信任蓝
    "high": "#C0392B",       # 高风险红
    "mid": "#E08A1E",        # 中风险琥珀
    "low": "#4A7E5A",        # 低风险绿
    "bg": "#F5F7FA",
    "panel": "#EEF2F6",      # 侧边栏中性层
    "text": "#1A2433",
    "muted": "#5B6B7E",
    "line": "#DCE3EC",
    # 语义浅底色
    "trust_bg": "#EAF2FA",
    "high_bg": "#F9E9E6",
    "mid_bg": "#FAF1E0",
    "low_bg": "#E8F1EB",
}

# 语义色 -> 对应浅底色
TINT = {
    COLORS["trust"]: COLORS["trust_bg"],
    COLORS["high"]: COLORS["high_bg"],
    COLORS["mid"]: COLORS["mid_bg"],
    COLORS["low"]: COLORS["low_bg"],
}


@st.cache_data(show_spinner=False)
def load_scored():
    """加载测试集带分数数据"""
    df = pd.read_csv(DATA_APP / "ieee_test_scored.csv")
    return df


def risk_level(prob):
    """风险等级分档（阈值见 RISK_HIGH / RISK_MID）"""
    if prob >= RISK_HIGH:
        return "高"
    if prob >= RISK_MID:
        return "中"
    return "低"


def level_color(level):
    return {"高": COLORS["high"], "中": COLORS["mid"], "低": COLORS["low"]}.get(level, COLORS["muted"])


def inject_css():
    """注入自定义样式：克制、专业、去模板化（Operate 模式）"""
    st.markdown(f"""
    <style>
    /* 全局背景与字体 */
    .stApp {{ background: {COLORS["bg"]}; }}
    html, body, [class*="css"] {{
        font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
        color: {COLORS["text"]};
    }}

    /* ===== 固定深蓝顶部品牌栏 ===== */
    .topbar {{
        position: fixed; top: 0; left: 0; right: 0; height: 54px; z-index: 999;
        background: linear-gradient(100deg, #0F2A45 0%, #16324F 55%, #1E4770 100%);
        display: flex; align-items: center; justify-content: space-between;
        padding: 0 22px; box-shadow: 0 2px 10px rgba(15,42,69,.28);
    }}
    .topbar-left {{ display: flex; align-items: center; gap: 11px; }}
    .topbar-logo {{ width: 26px; height: 26px; flex: none; }}
    .topbar-name {{ color: #fff; font-size: 1.12rem; font-weight: 800; letter-spacing: .12em; }}
    .topbar-name small {{ font-weight: 500; font-size: .68rem; letter-spacing: .18em;
                          color: #9FC0E2; margin-left: 10px; border-left: 1px solid #35557A;
                          padding-left: 10px; }}
    .topbar-right {{ color: #B9D2EA; font-size: .74rem; letter-spacing: .06em;
                     display: flex; align-items: center; gap: 8px; }}
    .topbar-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #35C48A;
                   box-shadow: 0 0 0 3px rgba(53,196,138,.18); }}
    /* 主内容与侧边栏下移，避开顶栏 */
    [data-testid="stAppViewContainer"] {{ padding-top: 54px; }}
    [data-testid="stSidebar"] {{ top: 54px; height: calc(100vh - 54px);
                                  background: {COLORS["panel"]}; }}
    [data-testid="stHeader"] {{ background: transparent; top: 54px; }}
    [data-testid="stToolbar"] {{ right: 14px; }}
    /* 数字等宽：仅用于数据/计量，不作装饰 */
    .mono, [data-testid="stDataFrame"] {{
        font-family: "Consolas", "Segoe UI", monospace;
        font-variant-numeric: tabular-nums;
    }}

    /* 侧边栏：第二中性层 */
    [data-testid="stSidebar"] {{ background: {COLORS["panel"]}; }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {{
        font-size: .8rem; text-transform: uppercase; letter-spacing: .08em;
        color: {COLORS["muted"]};
    }}

    /* 品牌区 */
    .brand {{ padding: 2px 2px 14px 2px; border-bottom: 1px solid {COLORS["line"]}; margin-bottom: 12px; }}
    .brand-name {{ font-size: 1.15rem; font-weight: 800; color: {COLORS["ink"]}; letter-spacing: .04em; }}
    .brand-sub {{ font-size: .72rem; color: {COLORS["muted"]}; margin-top: 2px; }}

    /* 顶部主标题 */
    .app-title {{
        font-size: 1.5rem; font-weight: 700; color: {COLORS["ink"]};
        letter-spacing: .5px; padding-bottom: 2px;
        border-bottom: 2px solid {COLORS["ink"]}; margin-bottom: 4px;
    }}
    .app-sub {{ color: {COLORS["muted"]}; font-size: .85rem; margin-bottom: 14px; }}

    /* KPI：全边框 + 语义浅底色，无单侧竖条 */
    .kpi-card {{
        background: #fff; border: 1px solid {COLORS["line"]};
        border-radius: 6px; padding: 12px 14px;
    }}
    .kpi-label {{ font-size: .75rem; color: {COLORS["muted"]}; }}
    .kpi-value {{ font-size: 1.45rem; font-weight: 700; font-family: Consolas, monospace;
                  font-variant-numeric: tabular-nums; margin-top: 2px; }}

    /* 风险标签 */
    .pill {{
        display:inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: .75rem; font-weight: 700; color:#fff;
    }}

    /* 区块标题 */
    .section-head {{
        font-size: 1.02rem; font-weight: 700; color: {COLORS["ink"]};
        margin-top: 22px; margin-bottom: 8px;
    }}
    /* 假设值提示 */
    .note {{
        background:#fff; border:1px dashed {COLORS["mid"]};
        border-radius:6px; padding:8px 12px; font-size:.8rem; color:{COLORS["muted"]};
    }}
    hr {{ margin: .6rem 0; border-color: {COLORS["line"]}; }}
    .stDataFrame {{ border:1px solid {COLORS["line"]}; border-radius:6px; }}

    /* 主按钮统一：仅主操作使用强调色 */
    .stButton > button[kind="primary"], .stDownloadButton > button {{
        background: {COLORS["ink"]}; color: #fff; border: 1px solid {COLORS["ink"]};
        border-radius: 6px; font-weight: 600;
    }}
    .stButton > button {{ border-radius: 6px; }}

    /* 浏览器表面主题化 */
    ::selection {{ background: {COLORS["trust"]}; color: #fff; }}
    *:focus-visible {{ outline: 2px solid {COLORS["trust"]}; outline-offset: 2px; }}
    a {{ text-underline-offset: 3px; }}
    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: #C2CCD8; border-radius: 8px; border: 2px solid {COLORS["bg"]}; }}
    ::-webkit-scrollbar-thumb:hover {{ background: #9FAEBE; }}
    </style>
    """, unsafe_allow_html=True)

    _logo = (
        '<svg class="topbar-logo" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<path d="M12 2l8 3v6.2c0 5-3.6 8.6-8 10.8C7.6 19.8 4 16.2 4 11.2V5l8-3z" '
        'stroke="#7FB0E0" stroke-width="1.5" fill="rgba(127,176,224,.12)"/>'
        '<path d="M8.4 12.1l2.4 2.4 4.8-5.2" stroke="#FFFFFF" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    st.markdown(
        f'<div class="topbar"><div class="topbar-left">{_logo}'
        '<span class="topbar-name">鉴锋<small>交易欺诈智能风控工作台</small></span></div>'
        '<div class="topbar-right"><span class="topbar-dot"></span>'
        '模型在线 · 时间切分测试环境</div></div>',
        unsafe_allow_html=True)


def brand_block():
    """侧边栏轻量分区（主品牌在顶部固定栏）"""
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-name" '
        'style="font-size:.82rem;letter-spacing:.14em;">风险运营</div>'
        '<div class="brand-sub">Risk Operations Console</div></div>',
        unsafe_allow_html=True)


def title_block(title, sub):
    st.markdown(f'<div class="app-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="app-sub">{sub}</div>', unsafe_allow_html=True)


def kpi_row(items):
    """items: list[(label, value, color?)]，全边框 + 语义浅底色 KPI 行"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value = item[0], item[1]
        accent = item[2] if len(item) > 2 else COLORS["trust"]
        tint = TINT.get(accent, "#fff")
        col.markdown(
            f'<div class="kpi-card" style="background:{tint}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="color:{accent}">{value}</div></div>',
            unsafe_allow_html=True)


def risk_pill(level):
    return (f'<span class="pill" style="background:{level_color(level)}">'
            f'{level}风险</span>')
