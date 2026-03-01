# FinBERT Sentiment Analysis

金融文本情感分析工具，基于 ProsusAI/finbert 预训练模型。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 分析单个文本
python scripts/analyze.py --text "The company reported strong earnings growth."

# 分析文件
python scripts/analyze.py --file input.txt --output results.json

# 批量分析
python scripts/analyze.py --batch texts.txt --output results.csv --format csv
```

## 功能特性

- ✅ 金融领域预训练模型
- ✅ 三分类：正面/负面/中性
- ✅ 输出置信度分数
- ✅ 支持批量处理
- ✅ JSON/CSV 格式输出

## 输出示例

```json
{
  "text": "Strong earnings beat expectations",
  "sentiment": "positive",
  "score": 0.95,
  "probabilities": {
    "positive": 0.95,
    "negative": 0.02,
    "neutral": 0.03
  }
}
```

## 注意事项

- 首次运行会下载模型（约 400MB）
- 适用于英文金融文本
- 建议使用 GPU 加速（可选）

## 许可证

MIT License
