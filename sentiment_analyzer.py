# -*- coding: utf-8 -*-
import jieba
import numpy as np

POSITIVE_WORDS = {
    '好', '不错', '满意', '喜欢', '棒', '优秀', '完美', '好评', '推荐', '赞',
    '开心', '高兴', '愉快', '舒服', '干净', '整洁', '热情', '友好', '耐心',
    '便宜', '实惠', '性价比高', '方便', '快捷', '安静', '舒适', '温馨',
    '美丽', '漂亮', '风景好', '服务好', '态度好', '环境好', '设施齐全',
    '值得', '再来', '还会来', '必去', '首选', '超赞', '满意', '满意极了',
    '顺利', '顺利', '贴心', '周到', '细致', '专业', '正规', '靠谱', '放心',
    '惊喜', '意外', '超出预期', '出乎意料', '完美', '绝佳', '顶级', '一流'
}

NEGATIVE_WORDS = {
    '差', '不好', '烂', '垃圾', '恶心', '讨厌', '失望', '不满意', '差评',
    '脏', '乱', '差', '破旧', '老旧', '坏', '故障', '问题', '麻烦',
    '慢', '晚', '迟到', '等待', '排队', '拥挤', '吵', '噪音', '闷热',
    '冷', '热', '不舒服', '难受', '后悔', '上当', '被骗', '坑', '贵',
    '不划算', '性价比低', '不值', '浪费', '糟糕', '恶劣', '极差', '最差',
    '再也不来', '永不光顾', '投诉', '维权', '举报', '差评', '差评如潮',
    '态度差', '服务差', '环境差', '设施差', '卫生差', '位置差', '交通差',
    '破旧', '陈旧', '老化', '损坏', '故障', '漏水', '断电', '没热水'
}

DEGREE_WORDS = {
    '非常': 2.0, '很': 1.5, '特别': 1.8, '极其': 2.0, '相当': 1.3,
    '比较': 1.2, '有点': 0.8, '稍微': 0.7, '不太': 0.5, '不怎么': 0.5
}

NEGATION_WORDS = {'不', '没', '无', '非', '未', '别', '莫', '休'}


class SimpleSentimentAnalyzer:
    def __init__(self):
        self.positive_words = POSITIVE_WORDS
        self.negative_words = NEGATIVE_WORDS
        self.degree_words = DEGREE_WORDS
        self.negation_words = NEGATION_WORDS
    
    def predict(self, texts):
        results = []
        for text in texts:
            score = self._analyze_sentiment(text)
            results.append([1 - score, score])
        return np.array(results)
    
    def _analyze_sentiment(self, text):
        if not text or not isinstance(text, str):
            return 0.5
        
        words = list(jieba.cut(text))
        pos_count = 0
        neg_count = 0
        last_degree = 1.0
        last_negation = False
        
        for i, word in enumerate(words):
            if word in self.degree_words:
                last_degree = self.degree_words[word]
                continue
            
            if word in self.negation_words:
                last_negation = not last_negation
                continue
            
            if word in self.positive_words:
                score = 1.0 * last_degree
                if last_negation:
                    neg_count += score
                else:
                    pos_count += score
                last_degree = 1.0
                last_negation = False
            
            elif word in self.negative_words:
                score = 1.0 * last_degree
                if last_negation:
                    pos_count += score
                else:
                    neg_count += score
                last_degree = 1.0
                last_negation = False
        
        total = pos_count + neg_count
        if total == 0:
            return 0.5
        
        sentiment_score = pos_count / total
        sentiment_score = 0.3 + sentiment_score * 0.4
        
        return sentiment_score


def get_sentiment_analyzer(use_litnlp=True):
    if use_litnlp:
        try:
            from litNlp.predict import SA_Model_Predict
            from setting import tokenize_path, sa_model_path_m
            return SA_Model_Predict(tokenize_path, sa_model_path_m, max_len=100)
        except (ImportError, Exception):
            pass
    
    print('警告: litNlp 不可用，使用基于规则的简单情感分析')
    return SimpleSentimentAnalyzer()
