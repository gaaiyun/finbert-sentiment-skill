"""
FinBERT Sentiment Analysis Tool
金融文本情感分析工具

默认使用 FinBERT 模型（首次运行会下载约 400MB 权重）。当 torch / transformers
未安装、或模型加载失败时，自动降级到 src/fallback.py 的词典规则法，保证在
无模型环境（CI / 离线 / 小流量）下也能给出情感方向。

也可显式设置环境变量 FINBERT_FORCE_FALLBACK=1 强制走词典法（不触碰模型）。
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 让 `python scripts/analyze.py` 与 `python -m scripts.analyze` 都能 import src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fallback import lexicon_sentiment


class FinBERTAnalyzer:
    """FinBERT 情感分析器（需要 torch + transformers + 下载模型）。"""

    backend = "finbert"

    def __init__(self, model_name="ProsusAI/finbert"):
        """初始化模型。torch / transformers 延迟导入，便于无依赖环境降级。"""
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self._torch = torch
        print(f"[加载] 加载模型: {model_name}", file=sys.stderr)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.labels = ['positive', 'negative', 'neutral']
        print("[完成] 模型加载完成", file=sys.stderr)

    def analyze(self, text):
        """分析单个文本。"""
        torch = self._torch
        inputs = self.tokenizer(
            text, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

        probs = predictions[0].tolist()
        label_idx = predictions.argmax().item()

        return {
            'text': text,
            'sentiment': self.labels[label_idx],
            'score': probs[label_idx],
            'backend': self.backend,
            'probabilities': {
                'positive': probs[0],
                'negative': probs[1],
                'neutral': probs[2],
            },
        }

    def analyze_batch(self, texts):
        """批量分析。"""
        return [self.analyze(text) for text in texts]

    def save_results(self, results, output_path, format='json'):
        """保存结果。"""
        output_path = Path(output_path)

        if format == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            import pandas as pd
            df = pd.DataFrame(results)
            df.to_csv(output_path, index=False, encoding='utf-8')

        print(f"[保存] 结果已保存到: {output_path}", file=sys.stderr)


class LexiconAnalyzer:
    """词典规则法分析器，与 FinBERTAnalyzer 接口一致（无需模型 / 依赖）。"""

    backend = "lexicon"

    def analyze(self, text):
        """分析单个文本，返回与 FinBERT 同形状的 dict。"""
        r = lexicon_sentiment(text)
        d = r.to_dict()
        # 与 FinBERT 输出对齐：补一个简单的概率分布占位
        d['probabilities'] = {
            'positive': float(r.score) if r.sentiment == 'positive' else 0.0,
            'negative': float(r.score) if r.sentiment == 'negative' else 0.0,
            'neutral': 1.0 if r.sentiment == 'neutral' else 0.0,
        }
        return d

    def analyze_batch(self, texts):
        return [self.analyze(text) for text in texts]

    def save_results(self, results, output_path, format='json'):
        output_path = Path(output_path)
        if format == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            import pandas as pd
            df = pd.DataFrame(results)
            df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"[保存] 结果已保存到: {output_path}", file=sys.stderr)


def build_analyzer(model_name="ProsusAI/finbert"):
    """构造分析器：优先 FinBERT，依赖缺失或加载失败时降级到词典法。

    设置环境变量 FINBERT_FORCE_FALLBACK=1 可强制走词典法（不下载模型）。
    """
    if os.environ.get("FINBERT_FORCE_FALLBACK"):
        print("[降级] FINBERT_FORCE_FALLBACK 已设置，使用词典规则法",
              file=sys.stderr)
        return LexiconAnalyzer()
    try:
        return FinBERTAnalyzer(model_name=model_name)
    except Exception as exc:  # noqa: BLE001 - 导入失败/模型加载失败都降级
        print(f"[降级] FinBERT 不可用（{type(exc).__name__}: {exc}），"
              f"改用词典规则法", file=sys.stderr)
        return LexiconAnalyzer()


def main():
    parser = argparse.ArgumentParser(description="FinBERT Sentiment Analysis")
    parser.add_argument('--text', help='单个文本')
    parser.add_argument('--file', help='输入文件路径')
    parser.add_argument('--batch', help='批量文本文件')
    parser.add_argument('--output', help='输出文件路径')
    parser.add_argument('--format', choices=['json', 'csv'], default='json',
                        help='输出格式')
    parser.add_argument('--model', default='ProsusAI/finbert',
                        help='FinBERT 模型名')

    args = parser.parse_args()

    analyzer = build_analyzer(model_name=args.model)

    if args.text:
        result = analyzer.analyze(args.text)
        print(json.dumps(result, indent=2, ensure_ascii=False))

        if args.output:
            analyzer.save_results([result], args.output, args.format)

    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()

        result = analyzer.analyze(text)
        print(json.dumps(result, indent=2, ensure_ascii=False))

        if args.output:
            analyzer.save_results([result], args.output, args.format)

    elif args.batch:
        with open(args.batch, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]

        results = analyzer.analyze_batch(texts)

        if args.output:
            analyzer.save_results(results, args.output, args.format)
        else:
            print(json.dumps(results, indent=2, ensure_ascii=False))

    else:
        parser.error("请提供 --text / --file / --batch 之一")


if __name__ == "__main__":
    main()
