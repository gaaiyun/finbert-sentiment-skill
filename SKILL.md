# FinBERT Sentiment Analysis

## 描述

基于 FinBERT 的金融文本情感分析工具。FinBERT 是在金融领域预训练的 BERT 模型，专门用于分析金融文本的情感倾向（正面/负面/中性）。

## 功能

- 📊 金融文本情感分析（正面/负面/中性）
- 📄 支持单文本和批量文本处理
- 🎯 输出情感分数和置信度
- 💾 支持 JSON/CSV 格式输出
- 🚀 基于 Hugging Face transformers

## 使用方法

### 基础命令

```bash
# 分析单个文本
python scripts/analyze.py --text "The company reported strong earnings growth."

# 分析文件
python scripts/analyze.py --file input.txt --output results.csv

# 批量分析
python scripts/analyze.py --batch texts.txt --output batch_results.json
```

### Python API

```python
from finbert_analyzer import FinBERTAnalyzer

analyzer = FinBERTAnalyzer()

# 单文本分析
result = analyzer.analyze("Stock prices surged after positive news.")
print(result)
# {'label': 'positive', 'score': 0.95, 'probabilities': {...}}

# 批量分析
texts = ["Good earnings", "Market crash", "Stable performance"]
results = analyzer.analyze_batch(texts)
```

## 安装

```bash
pip install -r requirements.txt
```

## 依赖

- transformers>=4.30.0
- torch>=2.0.0
- pandas>=2.0.0

## 输出格式

### JSON
```json
{
  "text": "The company reported strong earnings.",
  "sentiment": "positive",
  "score": 0.92,
  "probabilities": {
    "positive": 0.92,
    "negative": 0.03,
    "neutral": 0.05
  }
}
```

### CSV
```csv
text,sentiment,score,positive,negative,neutral
"Strong earnings",positive,0.92,0.92,0.03,0.05
```

## 注意事项

- 首次运行会自动下载模型（约 400MB）
- 建议使用 GPU 加速（可选）
- 适用于英文金融文本

## 作者

派蒙 (Paimon) - 基于 ProsusAI/finbert 二次开发

## 许可证

MIT License
