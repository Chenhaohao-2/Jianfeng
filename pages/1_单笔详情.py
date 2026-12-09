# -*- coding: utf-8 -*-
"""风控工作台 · 单笔详情与风险解释（P1）"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from app_utils import (COLORS, MODEL_PROFILES, ROOT, inject_css, brand_block,
                       title_block, risk_level, risk_pill)

inject_css()
brand_block()
prof = MODEL_PROFILES["ieee"]
title_block("单笔交易风险解释",
            f"展示模型判定依据：哪些特征推高 / 拉低欺诈概率（{prof['model']} 贡献分解，"
            f"前端口径 PR-AUC {prof['pr_auc']:.4f}）")

MODEL_DIR = ROOT / "outputs/fraud/ieee/models"
APP_DIR = ROOT / "data/app"


@st.cache_resource(show_spinner=False)
def load_model():
    """模型对象走 cache_resource（不可序列化对象不应放进 cache_data）。"""
    model = joblib.load(MODEL_DIR / "ieee_lgbm_latest.pkl")
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    return model


@st.cache_data(show_spinner=True)
def load_feature_cache():
    """读取离线预计算的测试集 409 维特征缓存（含交易号/标签等展示列）。

    历史窗口、频率/分组/目标编码等特征依赖训练集统计表与该 card1 历史序列，
    单条交易无法在页面现场独立重算，因此特征矩阵在训练阶段离线落盘，前端只做读取。
    """
    cache = pd.read_parquet(APP_DIR / "ieee_test_features.parquet")
    meta = json.loads((MODEL_DIR / "model_meta_latest.json").read_text(encoding="utf-8"))
    return cache, meta["features"]


cache, model_features = load_feature_cache()
model = load_model()

ids = cache["TransactionID"].tolist()
pick = st.selectbox("选择交易号（仅时间切分测试集）", ids)
row = cache[cache["TransactionID"] == pick].iloc[0]
x = row[model_features].to_frame().T.astype("float32")

prob = float(model.predict_proba(x)[0, 1])
level = risk_level(prob)

# 基础信息
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("交易号", int(pick))
c2.metric("第 N 天 / 小时", f"{int(row['day'])} / {int(row['hour'])}")
c3.metric("金额", f"{row['TransactionAmt']:.2f}")
c4.metric("真实标签", "欺诈" if int(row["isFraud"]) == 1 else "正常")
c5.markdown(f"**欺诈概率**　{prob:.4f}<br>{risk_pill(level)}",
            unsafe_allow_html=True)

# 特征贡献
contrib = model.predict(x, pred_contrib=True)[0]   # 末列为 base value
feat_imp = pd.DataFrame({
    "feature": model_features,
    "contrib": contrib[:len(model_features)],
    "value": x[model_features].iloc[0].values,
}).sort_values("contrib", ascending=False)

st.markdown('<div class="section-head">推高概率的特征 Top5</div>',
            unsafe_allow_html=True)
st.dataframe(feat_imp.head(5).rename(columns={
    "feature": "特征", "contrib": "贡献", "value": "该笔取值"}),
    use_container_width=True, hide_index=True)

st.markdown('<div class="section-head">拉低概率的特征 Top5</div>',
            unsafe_allow_html=True)
st.dataframe(feat_imp.tail(5).sort_values("contrib").rename(columns={
    "feature": "特征", "contrib": "贡献", "value": "该笔取值"}),
    use_container_width=True, hide_index=True)

st.markdown(
    f'<div class="note">说明：贡献为该特征相对基准值对欺诈概率的边际影响（LightGBM 自带 SHAP 式分解）。'
    f'{prof["note"]} PCA 脱敏列（V*）无原始业务含义，仅可用于风险排序，不可据此做业务归因。</div>',
    unsafe_allow_html=True)
