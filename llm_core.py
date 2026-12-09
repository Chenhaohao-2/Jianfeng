# -*- coding: utf-8 -*-
"""智能问答 · LLM 适配层与本地规则降级。

设计原则：
- 问答只能依据本项目已核实的资料，不允许模型编造指标或口径；
- 配置了兼容 OpenAI 协议的云端接口（环境变量）则调用 LLM，
  未配置或调用失败时自动降级到本地关键词规则，页面在任何环境下都能打开；
- 纯函数 / 适配器，不依赖 Streamlit，便于离线自测。

环境变量（均为可选项）：
- LLM_API_KEY   接口密钥（兼容回退 OPENAI_API_KEY / DEEPSEEK_API_KEY）
- LLM_BASE_URL  兼容 OpenAI 协议的接口地址，默认 DeepSeek
- LLM_MODEL     模型名，默认 deepseek-chat
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# ---------------------------------------------------------------- 项目事实资料
# 口径以落盘产物（scored CSV / model meta / 交接文档）为准；新增指标改动时同步此处。
PROJECT_FACTS = """
# 项目背景
- 课程：统计机器学习期末三人小组项目；主题：两个公开真实交易数据集上的不平衡欺诈检测。
- 流程：探索性分析 → 特征工程 → 多模型与融合横评 → 成本最优阈值决策 → Streamlit 工作台「鉴锋」。

# 数据集与前端实际加载的模型（评估均为时间切分：前 70% 训练、后 30% 测试）
## 欧洲信用卡集（UCI/Kaggle）
- 规模 284,807 笔，欺诈率 0.1727%（492 笔）；测试集 85,439 笔、欺诈 108 笔。
- 前端模型：RandomForest（250 棵 / 深度 20 / balanced_subsample），32 维特征。
- 32 维 = V1–V28（PCA 匿名主成分）+ 金额对数 amount_log + 小时正弦/余弦 hour_sin/hour_cos + 夜间标记 is_night。
- 时间切分测试集：PR-AUC 0.8214，ROC-AUC 0.9695。

## IEEE-CIS Fraud Detection
- 规模 590,540 笔，欺诈率 3.499%（20,663 笔）；测试集 177,162 笔、欺诈 6,125 笔。
- 前端模型：LightGBM（409 特征增强版，无不平衡处理），时间切分测试集 PR-AUC 0.5957、ROC-AUC 0.9220、best F1 0.5733、Prec@Top100 1.00、Prec@Top500 0.986。
- LightGBM 超参：n_estimators=500, num_leaves=63, learning_rate=0.05, subsample=0.9, colsample_bytree=0.7, min_child_samples=50, random_state=42。

# IEEE 409 维特征工程管线（本次涨分主力，PR-AUC 由基础特征版 0.5442 提升到 0.5957）
1. 时间与金额派生：day/hour/dow；amt_log=log1p(金额)；amt_is_round 凑整标记；amt_frac 金额小数；na_count 缺失计数。
2. 频率编码：card1–6、addr1/2、P/R_emaildomain、DeviceInfo、DeviceType 各取值在全样本中的出现频次 {字段}_freq。
3. 多键群体聚合：按 card1、addr1、card1+addr1、P_emaildomain 四组，对金额算 mean/std/max/cnt 与 amt_ratio（本笔/组内均值）。
4. UID 组合聚合：card1+addr1+P_emaildomain+card3 拼成近似账户键，算 uid_count/mean/std/max/ratio。
5. 历史时间窗口（仅取当前交易之前记录）：dt_diff 与上一笔时间间隔；amt_diff_prev 与上一笔金额差；amt_roll5/amt_roll10 同卡过去 5/10 笔滚动均值（shift(1) 后 rolling，不含当前及未来）。
6. 目标编码（防泄漏）：addr1、P_emaildomain、DeviceType、card4 只在训练集算平滑欺诈率，贝叶斯收缩（平滑常数 10，小样本向全局均值回退）；测试集只映射、缺失回填全局均值。
7. 类别编码与剔除：剩余非数值列 cat.codes 转整数；缺失率 >85% 的列剔除；剔除目标列、ID、时间戳。

# 成本与阈值口径
- 成本参数为研究假设值：漏报 C_FN=150、误报 C_FP=5，非真实机构损失。
- 最优阈值在全部切点上精确搜索（非分位粗网格）；IEEE 新模型成本最优阈值约 0.0233，捕获 83.1%，单笔期望成本约 1.5210。
- 两数据集欺诈率相差约 20 倍，成本只能比「降幅」，不能比绝对值。

# 仅作横评对照、未接入前端的模型
XGBoost、CatBoost、BalancedRandomForest、RUSBoost、Blend-均值、Blend-秩平均、Stacking(LR)、LogisticRegression、IsolationForest，以及留档的 fraud_lgbm.pkl。前端代码没有加载这些模型。

# 口径与局限（答辩需如实说明）
- 对外只报时间切分数字；随机交叉验证仅用于证明信息泄漏，不能当成绩。
- IEEE 竞赛测试集无标签，不能评估；全部评估在训练集内时间切分完成。
- 页面阈值为测试集最优结果，上线前需按机构实际损失与人力成本重新标定。
- 本次涨分主要来自特征工程；集成在 ROC 稳定性与成本决策上略有价值，PR-AUC 未超过最佳单模型。

# 前端页面（鉴锋工作台）
预警清单 / 单笔详情（概率拆解 + 特征贡献）/ 成本模拟器 / 分时段产品 / 监控复盘 / 数据接入分诊 / 信息完整度分层。
"""

SYSTEM_PROMPT = (
    "你是本课程交易欺诈检测项目的答辩答疑助手。只能依据下面提供的项目资料回答；"
    "资料里没有的数字、结论，不要编造，明确说明「项目资料中未提供」。"
    "回答用中文，简洁、分点，口径与资料一致；涉及成本参数时说明是研究假设值。\n\n"
    "【项目资料】\n" + PROJECT_FACTS
)


# ---------------------------------------------------------------- 配置检测
@dataclass
class LLMConfig:
    enabled: bool
    model: str
    base_url: str
    source: str


def detect_config() -> LLMConfig:
    """读取环境变量判断云端 LLM 是否可用；密钥名做兼容回退。"""
    key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
           or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    base = (os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com/v1").strip()
    model = (os.environ.get("LLM_MODEL") or "deepseek-chat").strip()
    return LLMConfig(enabled=bool(key), model=model, base_url=base,
                     source="deepseek" if "deepseek" in base else "openai-compatible")


# ---------------------------------------------------------------- 云端调用
def call_llm(question: str, history: list[dict], cfg: LLMConfig) -> str:
    """调用兼容 OpenAI 协议的 chat 接口；失败由上层捕获并降级。"""
    from openai import OpenAI

    key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
           or os.environ.get("DEEPSEEK_API_KEY"))
    client = OpenAI(api_key=key, base_url=cfg.base_url)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-6:]:                       # 只带最近 3 轮，控制上下文
        messages.append({"role": turn["role"], "content": turn["text"]})
    messages.append({"role": "user", "content": question})

    resp = client.chat.completions.create(
        model=cfg.model,
        messages=messages,
        temperature=0.2,
        timeout=20,
    )
    return (resp.choices[0].message.content or "").strip()


# ---------------------------------------------------------------- 本地规则降级
# 每条：(关键词列表, 答案)；按顺序命中即返回。
_RULES: list[tuple[list[str], str]] = [
    (["模型", "用什么", "哪个模型", "算法", "分类器"],
     "前端实际只加载两个模型：\n"
     "• 信用卡集：RandomForest（32 维），时间切分 PR-AUC 0.8214、ROC 0.9695；\n"
     "• IEEE-CIS：LightGBM（409 特征增强版，无处理），PR-AUC 0.5957、ROC 0.9220。\n"
     "XGBoost、CatBoost、BalancedRF、RUSBoost、Blend、Stacking(LR)、LR、IsolationForest 仅作横评对照，前端未接入。"),
    (["特征工程", "特征", "怎么构造", "维度", "409", "涨分", "提升"],
     "IEEE 409 维特征分七类：① 时间金额派生（day/hour/dow、金额对数、凑整、零头、缺失计数）；"
     "② 卡号/地址/邮箱/设备频率编码；③ card1、addr1、card1+addr1、P_emaildomain 四组群体金额聚合；"
     "④ card1+addr1+邮箱+card3 的 UID 组合聚合；⑤ 同卡历史窗口（时间间隔、金额差、5/10 笔滚动均值，只用过去交易）；"
     "⑥ 四字段平滑目标编码（仅训练集拟合，防泄漏）；⑦ 类别编码与缺失剔除。"
     "同一 LightGBM 下，PR-AUC 由基础特征版 0.5442 提升到 0.5957。"),
    (["指标", "成绩", "auc", "pr", "roc", "f1", "精确率", "召回", "top"],
     "时间切分测试集结果：\n"
     "• 信用卡 RandomForest：PR-AUC 0.8214、ROC-AUC 0.9695；\n"
     "• IEEE LightGBM：PR-AUC 0.5957、ROC-AUC 0.9220、best F1 0.5733、Prec@Top100 1.00、Prec@Top500 0.986。\n"
     "PR-AUC 是不平衡场景下的主指标，比 ROC 更可靠。"),
    (["成本", "阈值", "漏报", "误报", "报警", "复核", "工作", "费用", "损失"],
     "成本参数是研究假设值：漏报 150、误报 5（非真实机构数据）。最优阈值在全部切点上精确搜索；"
     "IEEE 新模型成本最优阈值约 0.0233，捕获 83.1% 欺诈，单笔期望成本约 1.5210。"
     "阈值上线前需按机构实际损失与人力成本重新标定。"),
    (["切分", "划分", "训练集", "测试集", "交叉验证", "cv", "泄漏", "时间"],
     "评估按交易时间前 70% 训练、后 30% 测试，模拟「用过去预测未来」。"
     "随机交叉验证只作为信息泄漏对照，不作为对外成绩；目标编码、群体统计的拟合口径与训练集一致，历史窗口只用过去交易。"),
    (["数据", "数据集", "规模", "多少笔", "欺诈率", "信用卡", "ieee", "cis"],
     "• 信用卡集：284,807 笔，欺诈率 0.1727%（492 笔），测试 85,439 笔、欺诈 108；\n"
     "• IEEE-CIS：590,540 笔，欺诈率 3.499%（20,663 笔），测试 177,162 笔、欺诈 6,125。\n"
     "两数据集欺诈率相差约 20 倍，成本只能比降幅，不能比绝对值。"),
    (["不平衡", "采样", "加权", "欠采样", "class_weight", "scale", "样本均衡"],
     "结论是策略随欺诈率反转：信用卡（0.17% 正样本极少）class_weight 加权有帮助；"
     "IEEE（3.5% 正样本已足够）无处理训练最好，加权 / 欠采样反而掉点。"),
    (["页面", "功能", "怎么用", "工作台", "清单", "详情", "模拟器", "复盘", "分诊", "分层"],
     "工作台共七页：预警清单（按概率排序筛选导出）、单笔详情（概率拆解与特征贡献）、成本模拟器（调成本比看最优阈值）、"
     "分时段产品（小时/日度/产品/热力图）、监控复盘（阈值可调的 KPI、混淆矩阵、PR 曲线）、数据接入分诊、信息完整度分层。"),
    (["局限", "不足", "缺点", "假设", "注意", "答辩", "风险", "为什么"],
     "需如实说明的局限：① 成本参数为研究假设值；② 两数据集欺诈率差约 20 倍，成本只能比降幅；"
     "③ IEEE 竞赛测试集无标签，不能评估；④ 页面阈值为测试集结果，上线需重新标定；"
     "⑤ 涨分主要来自特征工程，集成未在 PR-AUC 上超过最佳单模型。"),
]

_FALLBACK = (
    "这个问题超出了本地规则能直接回答的范围。当前为本地规则模式（未配置云端 LLM 接口），"
    "你可以换用这些方向提问：用了什么模型、特征工程怎么做、指标是多少、成本与阈值口径、数据集规模、"
    "不平衡策略、页面功能、项目局限。若在环境变量配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，可启用云端答疑。"
)


def local_answer(question: str) -> str:
    q = question.lower()
    for keywords, answer in _RULES:
        if any(k in q for k in keywords):
            return answer
    return _FALLBACK


def answer(question: str, history: list[dict] | None = None) -> tuple[str, str]:
    """返回 (回答文本, 来源标记)；来源为 'llm' 或 'local'。"""
    history = history or []
    cfg = detect_config()
    if cfg.enabled:
        try:
            text = call_llm(question, history, cfg)
            if text:
                return text, "llm"
        except Exception:                       # 网络/密钥/模型异常 → 降级本地
            pass
    return local_answer(question), "local"
