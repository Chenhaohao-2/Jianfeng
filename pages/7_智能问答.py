# -*- coding: utf-8 -*-
"""鉴锋 · 项目智能问答（P7）

基于本项目已核实的模型、特征工程与口径资料答疑：
- 配置了兼容 OpenAI 协议的云端接口（环境变量）则走 LLM；
- 未配置或调用失败时自动降级到本地关键词规则，页面始终可打开。
"""
import streamlit as st

from app_utils import COLORS, inject_css, brand_block, title_block
from llm_core import PROJECT_FACTS, detect_config, answer

inject_css()
brand_block()
cfg = detect_config()
title_block("项目智能问答",
            "依据本项目已核实的模型、特征工程与口径资料答疑；未配置云端接口时走本地规则")

# 当前接入状态
if cfg.enabled:
    st.caption(f"当前模式：云端 LLM（{cfg.source} · {cfg.model}），回答仅基于下方项目资料")
else:
    st.caption("当前模式：本地规则问答；配置环境变量 "
               "`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` 后可启用云端 LLM")

# 问答依据的资料（透明可见，避免黑盒）
with st.expander("问答依据的项目资料摘要", expanded=False):
    st.markdown(PROJECT_FACTS)

# ---------------------------------------------------------------- 会话状态
if "chat" not in st.session_state:
    st.session_state.chat = []

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg["role"] == "assistant":
            tag = "云端 LLM" if msg.get("source") == "llm" else "本地规则"
            st.caption(f"来源：{tag}")

# ---------------------------------------------------------------- 输入与作答
if prompt := st.chat_input("问问模型选型、特征工程、指标、成本口径、不平衡策略或项目局限…"):
    st.session_state.chat.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("作答中…"):
            text, source = answer(prompt, st.session_state.chat[:-1])
        st.markdown(text)
        st.caption(f"来源：{'云端 LLM' if source == 'llm' else '本地规则'}")
    st.session_state.chat.append({"role": "assistant", "text": text, "source": source})

# ---------------------------------------------------------------- 清空对话
if st.session_state.chat:
    if st.button("清空对话"):
        st.session_state.chat = []
        st.rerun()
