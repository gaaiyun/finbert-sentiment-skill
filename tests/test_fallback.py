"""fallback.py 测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fallback import (
    FINBERT_LABEL_ORDERS,
    FallbackResult,
    aggregate_sentiments,
    label_from_probs,
    lexicon_batch,
    lexicon_sentiment,
)


# --- lexicon_sentiment -------------------------------------------

def test_positive_strong_signal():
    r = lexicon_sentiment("Apple beats Q3 expectations with strong growth")
    assert r.sentiment == "positive"
    assert r.score > 0
    assert len(r.matched_positive) >= 2


def test_negative_strong_signal():
    r = lexicon_sentiment("Major scandal: company faces bankruptcy and lawsuit")
    assert r.sentiment == "negative"
    assert r.score > 0


def test_neutral_no_keywords():
    r = lexicon_sentiment("The company released a product today")
    assert r.sentiment == "neutral"
    assert r.score == 0.0


def test_empty_input():
    r = lexicon_sentiment("")
    assert r.sentiment == "neutral"
    assert r.score == 0.0


def test_chinese_positive():
    r = lexicon_sentiment("公司业绩超预期，强劲增长")
    assert r.sentiment == "positive"


def test_chinese_negative():
    r = lexicon_sentiment("公司面临诉讼调查，股价下跌")
    assert r.sentiment == "negative"


def test_mixed_signals_lean_positive():
    """同时有 positive 和 negative：按数量差给方向。
    'strong' + 'growth' 两个正面词 vs 'lawsuit' 一个负面词 →
    score = (2-1)/3 ≈ 0.33 > 0.1 → positive。
    """
    r = lexicon_sentiment("strong growth but lawsuit pending")
    assert r.sentiment == "positive"
    assert len(r.matched_positive) == 2
    assert len(r.matched_negative) == 1


def test_mixed_signals_balanced_is_neutral():
    """正负词数量相等 → score = 0 → neutral。"""
    r = lexicon_sentiment("growth but lawsuit")
    assert len(r.matched_positive) == 1
    assert len(r.matched_negative) == 1
    assert r.sentiment == "neutral"


def test_case_insensitive():
    r = lexicon_sentiment("APPLE BEATS Q3")
    # 'beat' in 'beats' 应该被匹配（lower 后）
    # APPLE 不在词典，BEATS 在
    assert any("beat" in m.lower() for m in r.matched_positive)


def test_to_dict_serializable():
    import json
    r = lexicon_sentiment("strong beats")
    d = r.to_dict()
    json.dumps(d)


def test_matched_lists_populated():
    r = lexicon_sentiment("breakthrough growth strong rally")
    assert len(r.matched_positive) >= 3
    assert r.matched_negative == []


# --- lexicon_batch ------------------------------------------------

def test_batch_processes_all():
    texts = ["strong growth", "lawsuit pending", "ordinary day"]
    results = lexicon_batch(texts)
    assert len(results) == 3
    assert results[0].sentiment == "positive"
    assert results[1].sentiment == "negative"
    assert results[2].sentiment == "neutral"


def test_batch_empty_list():
    assert lexicon_batch([]) == []


# --- label_from_probs ---------------------------------------------

def test_label_from_probs_prosusai_positive():
    # ProsusAI 顺序：positive, negative, neutral
    assert label_from_probs([0.8, 0.1, 0.1]) == "positive"


def test_label_from_probs_prosusai_negative():
    assert label_from_probs([0.1, 0.8, 0.1]) == "negative"


def test_label_from_probs_prosusai_neutral():
    assert label_from_probs([0.1, 0.1, 0.8]) == "neutral"


def test_label_from_probs_yiyang_order_different():
    """yiyanghkust 的顺序是 [neutral, positive, negative]，第二个最大应是 positive。"""
    label = label_from_probs([0.1, 0.8, 0.1],
                              model_name="yiyanghkust/finbert-tone")
    assert label == "positive"


def test_label_from_probs_wrong_length_raises():
    with pytest.raises(ValueError, match="长度"):
        label_from_probs([0.5, 0.5])


def test_label_from_probs_unknown_model_uses_default():
    """未知模型 fallback 到 ProsusAI 顺序。"""
    label = label_from_probs([0.8, 0.1, 0.1], model_name="some/unknown-model")
    # ProsusAI 顺序：第一个最大 → positive
    assert label == "positive"


def test_finbert_label_orders_has_main_variants():
    assert "ProsusAI/finbert" in FINBERT_LABEL_ORDERS
    assert "yiyanghkust/finbert-tone" in FINBERT_LABEL_ORDERS


# --- aggregate_sentiments -----------------------------------------

def test_aggregate_empty():
    a = aggregate_sentiments([])
    assert a["n"] == 0
    assert a["signal"] == "neutral"


def test_aggregate_dominant_positive():
    results = [
        {"sentiment": "positive", "score": 0.9},
        {"sentiment": "positive", "score": 0.7},
        {"sentiment": "negative", "score": 0.3},
    ]
    a = aggregate_sentiments(results)
    assert a["n"] == 3
    assert a["signal"] == "positive"
    assert a["label_dist"]["positive"] == 2


def test_aggregate_score_weighted():
    """signal 是按 score 加权，不是按数量。"""
    results = [
        {"sentiment": "positive", "score": 0.1},
        {"sentiment": "positive", "score": 0.1},
        {"sentiment": "negative", "score": 0.9},   # 一个但很强
    ]
    a = aggregate_sentiments(results)
    # negative 总分 0.9 > positive 总分 0.2 → 主导信号是 negative
    assert a["signal"] == "negative"


def test_aggregate_handles_missing_score():
    """没有 score 字段也能跑（默认 0）。"""
    results = [{"sentiment": "positive"}, {"sentiment": "negative"}]
    a = aggregate_sentiments(results)
    assert a["n"] == 2


def test_aggregate_label_dist_completeness():
    results = [
        {"sentiment": "positive", "score": 1},
        {"sentiment": "neutral", "score": 1},
        {"sentiment": "negative", "score": 1},
        {"sentiment": "positive", "score": 1},
    ]
    a = aggregate_sentiments(results)
    assert a["label_dist"]["positive"] == 2
    assert a["label_dist"]["neutral"] == 1
    assert a["label_dist"]["negative"] == 1
