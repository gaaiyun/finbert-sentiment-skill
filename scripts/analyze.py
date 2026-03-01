"""
FinBERT Sentiment Analysis Tool
金融文本情感分析工具
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import json
import argparse
from pathlib import Path

class FinBERTAnalyzer:
    """FinBERT 情感分析器"""
    
    def __init__(self, model_name="ProsusAI/finbert"):
        """初始化模型"""
        print(f"[加载] 加载模型: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.labels = ['positive', 'negative', 'neutral']
        print("[完成] 模型加载完成")
    
    def analyze(self, text):
        """分析单个文本"""
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        probs = predictions[0].tolist()
        label_idx = predictions.argmax().item()
        
        result = {
            'text': text,
            'sentiment': self.labels[label_idx],
            'score': probs[label_idx],
            'probabilities': {
                'positive': probs[0],
                'negative': probs[1],
                'neutral': probs[2]
            }
        }
        
        return result
    
    def analyze_batch(self, texts):
        """批量分析"""
        results = []
        for text in texts:
            result = self.analyze(text)
            results.append(result)
        return results
    
    def save_results(self, results, output_path, format='json'):
        """保存结果"""
        output_path = Path(output_path)
        
        if format == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            df = pd.DataFrame(results)
            df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"[保存] 结果已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="FinBERT Sentiment Analysis")
    parser.add_argument('--text', help='单个文本')
    parser.add_argument('--file', help='输入文件路径')
    parser.add_argument('--batch', help='批量文本文件')
    parser.add_argument('--output', help='输出文件路径')
    parser.add_argument('--format', choices=['json', 'csv'], default='json', help='输出格式')
    
    args = parser.parse_args()
    
    analyzer = FinBERTAnalyzer()
    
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

if __name__ == "__main__":
    main()
