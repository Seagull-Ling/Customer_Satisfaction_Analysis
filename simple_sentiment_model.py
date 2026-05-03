# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import jieba
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

VECTORIZER_PATH = 'model_saved/tfidf_vectorizer.pkl'
MODEL_PATH = 'model_saved/sentiment_model.pkl'

def chinese_tokenize(text):
    if pd.isna(text) or text is None:
        return ""
    return " ".join(jieba.lcut(str(text)))

def preprocess_texts(texts):
    processed = []
    for text in texts:
        processed.append(chinese_tokenize(text))
    return processed

class SimpleSentimentModel:
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.is_trained = False
    
    def train(self, train_data_path='data/label_comment.csv', test_size=0.2, random_state=42):
        df = pd.read_csv(train_data_path)
        
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("训练数据必须包含 'text' 和 'label' 列")
        
        texts = df['text'].tolist()
        labels = df['label'].tolist()
        
        processed_texts = preprocess_texts(texts)
        
        X_train, X_test, y_train, y_test = train_test_split(
            processed_texts, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        self.model = LogisticRegression(
            C=1.0,
            solver='liblinear',
            class_weight='balanced',
            random_state=random_state
        )
        
        self.model.fit(X_train_vec, y_train)
        
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"模型训练完成！")
        print(f"测试集准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['负面', '正面']))
        
        self.is_trained = True
        
        return {
            'accuracy': accuracy,
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'total_samples': len(texts)
        }
    
    def predict(self, texts):
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用 train() 方法或 load() 方法加载已训练的模型")
        
        processed_texts = preprocess_texts(texts)
        X_vec = self.vectorizer.transform(processed_texts)
        
        probas = self.model.predict_proba(X_vec)
        
        results = []
        for proba in probas:
            results.append([proba[0], proba[1]])
        
        return results
    
    def predict_single(self, text):
        results = self.predict([text])
        return results[0]
    
    def save(self, vectorizer_path=VECTORIZER_PATH, model_path=MODEL_PATH):
        if not self.is_trained:
            raise ValueError("模型未训练，无法保存")
        
        os.makedirs(os.path.dirname(vectorizer_path), exist_ok=True)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"模型已保存到:")
        print(f"  - Vectorizer: {vectorizer_path}")
        print(f"  - Model: {model_path}")
    
    def load(self, vectorizer_path=VECTORIZER_PATH, model_path=MODEL_PATH):
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer 文件不存在: {vectorizer_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        self.is_trained = True
        print(f"模型已加载成功！")
        return True

def train_and_save():
    model = SimpleSentimentModel()
    results = model.train()
    model.save()
    return model, results

def load_or_train():
    model = SimpleSentimentModel()
    
    if os.path.exists(VECTORIZER_PATH) and os.path.exists(MODEL_PATH):
        try:
            model.load()
            return model
        except Exception as e:
            print(f"加载模型失败: {e}，将重新训练...")
    
    return train_and_save()[0]

if __name__ == '__main__':
    model = load_or_train()
    
    test_texts = [
        "这家酒店真的很不错，服务态度很好，房间干净整洁",
        "太糟糕了，房间很脏，服务态度很差",
        "一般般，没有特别好也没有特别差"
    ]
    
    predictions = model.predict(test_texts)
    
    print("\n测试预测结果:")
    for text, pred in zip(test_texts, predictions):
        sentiment = "正面" if pred[1] >= 0.6 else "负面" if pred[1] <= 0.4 else "中性"
        print(f"文本: {text}")
        print(f"  - 负面概率: {pred[0]:.4f}")
        print(f"  - 正面概率: {pred[1]:.4f}")
        print(f"  - 情感倾向: {sentiment}")
        print()
