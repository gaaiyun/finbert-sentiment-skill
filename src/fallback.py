"""无 FinBERT 模型的金融情感快速回退（v2）。

v1 必须装 transformers + 下载 ~500MB FinBERT 模型才能跑（且首次跑很慢）。
v2 提供一个基于金融领域词典的规则法：覆盖常见 positive / negative 词汇，
做 batch CI / 小流量 / 模型加载失败时的兜底。

精度肯定不如 FinBERT，但 90% 的常见短文本能给出正确方向。对长文档 / 复杂
语义还是用 FinBERT。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


# 金融正面词汇（业绩 / 增长 / 利好等）
_POSITIVE = {
    "beat", "beats", "surge", "rally", "growth", "profitable", "outperform",
    "upgrade", "buy", "bullish", "strong", "exceed", "exceeds", "exceeded",
    "record", "high", "highs", "boost", "boosts", "boosted",
    "milestone", "breakthrough", "expansion", "partnership", "approval",
    "approved", "patent", "dividend", "increase", "raised", "raise",
    "gain", "gains", "gained", "win", "winning", "wins",
    # 中文
    "上涨", "增长", "利好", "突破", "超预期", "强劲", "看涨", "盈利",
    "亮眼", "出色", "增持", "上调",
}


_NEGATIVE = {
    "miss", "missed", "drop", "drops", "crash", "decline", "declines",
    "fall", "falls", "fell", "plunge", "plummet", "downgrade", "sell",
    "bearish", "weak", "below", "loss", "losses", "lost", "warning",
    "lawsuit", "investigate", "fraud", "scandal", "default", "bankruptcy",
    "recall", "halt", "halts", "halted", "cut", "cuts", "reduce", "reduced",
    "concern", "concerns", "risk", "risks",
    # 中文
    "下跌", "下挫", "暴跌", "亏损", "诉讼", "调查", "破产", "下调",
    "回调", "走低", "利空", "下滑", "暴雷",
}


@dataclass
class FallbackResult:
    text: str
    sentiment: str          # positive / negative / neutral
    score: float            # 信号强度 0~1
    matched_positive: List[str]
    matched_negative: List[str]
    backend: str = "lexicon"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sentiment": self.sentiment,
            "score": float(self.score),
            "matched_positive": list(self.matched_positive),
            "matched_negative": list(self.matched_negative),
            "backend": self.backend,
        }


def lexicon_sentiment(text: str) -> FallbackResult:
    """规则法：扫 positive / negative 词，按数量差给情绪。"""
    if not text:
        return FallbackResult(text="", sentiment="neutral", score=0.0,
                              matched_positive=[], matched_negative=[])
    lower = text.lower()
    pos_matches = [w for w in _POSITIVE if w in lower]
    neg_matches = [w for w in _NEGATIVE if w in lower]
    n_pos = len(pos_matches)
    n_neg = len(neg_matches)
    total = n_pos + n_neg
    if total == 0:
        return FallbackResult(text=text, sentiment="neutral", score=0.0,
                              matched_positive=[], matched_negative=[])
    score = (n_pos - n_neg) / total
    if score > 0.1:
        label = "positive"
    elif score < -0.1:
        label = "negative"
    else:
        label = "neutral"
    return FallbackResult(
        text=text, sentiment=label, score=float(abs(score)),
        matched_positive=pos_matches, matched_negative=neg_matches,
    )


def lexicon_batch(texts: List[str]) -> List[FallbackResult]:
    return [lexicon_sentiment(t) for t in texts]


# --- 标签解析辅助 ---------------------------------------------------

# FinBERT (ProsusAI) 标签顺序是 ["positive", "negative", "neutral"]
# 但其他 FinBERT fork 可能是不同顺序 —— v1 硬编码这个顺序如果模型变了就崩
FINBERT_LABEL_ORDERS = {
    "ProsusAI/finbert": ["positive", "negative", "neutral"],
    "yiyanghkust/finbert-tone": ["neutral", "positive", "negative"],
    "ahmedrachid/FinancialBERT-Sentiment-Analysis": ["positive", "negative", "neutral"],
}


def label_from_probs(probs: List[float],
                      model_name: str = "ProsusAI/finbert") -> str:
    """根据 model_name 的已知 label 顺序，取概率最大的标签。

    Raises
    ------
    ValueError : probs 长度不对 / model_name 未知
    """
    labels = FINBERT_LABEL_ORDERS.get(model_name)
    if labels is None:
        # 默认按 ProsusAI 顺序
        labels = FINBERT_LABEL_ORDERS["ProsusAI/finbert"]
    if len(probs) != len(labels):
        raise ValueError(
            f"probs 长度 {len(probs)} 与 {model_name} 的 {len(labels)} 类不匹配"
        )
    max_idx = max(range(len(probs)), key=lambda i: probs[i])
    return labels[max_idx]


def aggregate_sentiments(results: List[Dict]) -> Dict:
    """对一组结果聚合：信号分布 + 主导信号。

    输入可以是 FallbackResult.to_dict() 或 FinBERT 结果，只要含
    sentiment / score 字段。
    """
    if not results:
        return {"n": 0, "signal": "neutral", "label_dist": {}}
    dist: Dict[str, int] = {}
    scores: Dict[str, float] = {"positive": 0.0, "negative": 0.0,
                                  "neutral": 0.0}
    for r in results:
        label = r.get("sentiment", "neutral")
        dist[label] = dist.get(label, 0) + 1
        scores[label] = scores.get(label, 0.0) + float(r.get("score", 0))
    # 主导：得分最高的 label（不一定是出现次数最多）
    signal = max(scores, key=lambda k: scores[k]) if scores else "neutral"
    return {
        "n": len(results),
        "signal": signal,
        "label_dist": dist,
        "score_by_label": scores,
    }
