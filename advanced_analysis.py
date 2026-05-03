# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import re
import os
from datetime import datetime
from setting import *

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

ADVANCED_OUTPUT_PATH = 'advanced_analysis_results'


def ensure_output_dir():
    if not os.path.exists(ADVANCED_OUTPUT_PATH):
        os.makedirs(ADVANCED_OUTPUT_PATH)
        print(f'{ADVANCED_OUTPUT_PATH} 文件夹已创建')


def get_sentiment_model():
    try:
        from litNlp.predict import SA_Model_Predict
        if os.path.exists(sa_model_path_m) and os.path.exists(tokenize_path):
            return SA_Model_Predict(tokenize_path, sa_model_path_m, max_len=100)
    except (ImportError, Exception):
        pass
    
    from sentiment_analyzer import SimpleSentimentAnalyzer
    print('警告: 使用基于规则的简单情感分析（litNlp或预训练模型不可用）')
    return SimpleSentimentAnalyzer()


def parse_date(post_time_str):
    match = re.search(r'(\d{4})-(\d{1,2})-(\d{1,2})', str(post_time_str))
    if match:
        return '-'.join(match.groups())
    return None


def safe_float_convert(value, default=3.0):
    if pd.isna(value):
        return default
    try:
        value_str = str(value).strip()
        match = re.search(r'(\d+\.?\d*)', value_str)
        if match:
            return float(match.group(1))
        return default
    except (ValueError, TypeError):
        return default


def get_sentiment_category(score, positive_threshold=0.6, negative_threshold=0.4):
    if score >= positive_threshold:
        return '正面'
    elif score <= negative_threshold:
        return '负面'
    else:
        return '中性'


class SentimentTrendAnalyzer:
    def __init__(self, data_path='data/xiecheng_ugc.csv'):
        self.data = pd.read_csv(data_path)
        self.sa_model = None
        self._preprocess_data()
    
    def _preprocess_data(self):
        self.data['user_score'] = self.data['user_score'].apply(safe_float_convert)
        self.data['date'] = self.data['post_time'].apply(parse_date)
        self.data = self.data.dropna(subset=['date'])
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.data['year_month'] = self.data['date'].dt.to_period('M')
        self.data['year'] = self.data['date'].dt.year
        self.data['month'] = self.data['date'].dt.month
    
    def _load_model(self):
        if self.sa_model is None:
            self.sa_model = get_sentiment_model()
        return self.sa_model
    
    def analyze_sentiment_trend(self):
        print('开始情感趋势分析...')
        ensure_output_dir()
        
        model = self._load_model()
        
        texts = self.data['content'].tolist()
        sentiments = model.predict(texts)
        self.data['sentiment_score'] = [s[1] for s in sentiments]
        self.data['sentiment_category'] = self.data['sentiment_score'].apply(get_sentiment_category)
        
        monthly_stats = self.data.groupby('year_month').agg({
            'sentiment_score': ['mean', 'count'],
            'sentiment_category': lambda x: x.value_counts().to_dict()
        }).reset_index()
        
        monthly_stats.columns = ['year_month', 'avg_sentiment', 'comment_count', 'sentiment_dist']
        
        for col in ['正面', '中性', '负面']:
            monthly_stats[col] = monthly_stats['sentiment_dist'].apply(
                lambda x: x.get(col, 0)
            )
        
        monthly_stats['total'] = monthly_stats[['正面', '中性', '负面']].sum(axis=1)
        for col in ['正面', '中性', '负面']:
            monthly_stats[f'{col}_ratio'] = monthly_stats[col] / monthly_stats['total']
        
        monthly_stats['year_month_str'] = monthly_stats['year_month'].astype(str)
        
        self._plot_sentiment_trend(monthly_stats)
        self._plot_sentiment_ratio_trend(monthly_stats)
        
        monthly_stats.to_csv(
            f'{ADVANCED_OUTPUT_PATH}/sentiment_trend_monthly.csv', 
            index=False, 
            encoding='utf-8-sig'
        )
        print(f'情感趋势分析完成，结果已保存到 {ADVANCED_OUTPUT_PATH}/')
        
        return self.data
    
    def _plot_sentiment_trend(self, monthly_stats):
        fig, ax1 = plt.subplots(figsize=(14, 7))
        
        ax1.plot(monthly_stats['year_month_str'], monthly_stats['avg_sentiment'], 
                'b-o', linewidth=2, markersize=8, label='平均情感得分')
        ax1.set_xlabel('时间（年月）')
        ax1.set_ylabel('平均情感得分', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        ax1.set_ylim(0, 1)
        ax1.legend(loc='upper left')
        plt.xticks(rotation=45)
        
        ax2 = ax1.twinx()
        ax2.bar(monthly_stats['year_month_str'], monthly_stats['comment_count'], 
               alpha=0.3, color='gray', label='评论数量')
        ax2.set_ylabel('评论数量', color='gray')
        ax2.tick_params(axis='y', labelcolor='gray')
        ax2.legend(loc='upper right')
        
        plt.title('情感趋势分析 - 平均情感得分与评论数量')
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/sentiment_trend_line.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('情感趋势折线图已保存')
    
    def _plot_sentiment_ratio_trend(self, monthly_stats):
        fig, ax = plt.subplots(figsize=(14, 7))
        
        x = range(len(monthly_stats))
        width = 0.25
        
        ax.bar([i - width for i in x], monthly_stats['正面_ratio'], width, 
               label='正面', color='#2ecc71', alpha=0.8)
        ax.bar(x, monthly_stats['中性_ratio'], width, 
               label='中性', color='#f1c40f', alpha=0.8)
        ax.bar([i + width for i in x], monthly_stats['负面_ratio'], width, 
               label='负面', color='#e74c3c', alpha=0.8)
        
        ax.set_xlabel('时间（年月）')
        ax.set_ylabel('比例')
        ax.set_title('情感比例趋势分析')
        ax.set_xticks(x)
        ax.set_xticklabels(monthly_stats['year_month_str'], rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/sentiment_ratio_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('情感比例趋势图已保存')


class UserProfiler:
    def __init__(self, data_with_sentiment):
        self.data = data_with_sentiment.copy()
        self.user_profiles = None
    
    def extract_topics_from_text(self, text):
        found_topics = []
        text_lower = str(text).lower()
        for topic, keywords in topic_words_list.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_topics.append(topic)
                    break
        return found_topics
    
    def build_user_profiles(self):
        print('开始用户画像构建...')
        ensure_output_dir()
        
        self.data['topics'] = self.data['content'].apply(self.extract_topics_from_text)
        
        user_groups = self.data.groupby('user_name').agg({
            'content': 'count',
            'user_score': ['mean', 'min', 'max'],
            'sentiment_score': ['mean', 'min', 'max'],
            'sentiment_category': lambda x: x.value_counts().to_dict(),
            'topics': lambda x: [t for sublist in x for t in sublist]
        }).reset_index()
        
        user_groups.columns = [
            'user_name', 'comment_count', 'avg_score', 'min_score', 'max_score',
            'avg_sentiment', 'min_sentiment', 'max_sentiment', 'sentiment_dist', 'all_topics'
        ]
        
        user_groups['topic_counts'] = user_groups['all_topics'].apply(Counter)
        
        user_groups['dominant_topic'] = user_groups['topic_counts'].apply(
            lambda x: x.most_common(1)[0][0] if x else '无'
        )
        
        user_groups = self._classify_users(user_groups)
        
        user_profiles_output = user_groups[[
            'user_name', 'comment_count', 'avg_score', 'avg_sentiment',
            'dominant_topic', 'user_segment', 'segment_description'
        ]].copy()
        
        user_profiles_output.to_csv(
            f'{ADVANCED_OUTPUT_PATH}/user_profiles.csv', 
            index=False, 
            encoding='utf-8-sig'
        )
        
        self._plot_user_segments(user_groups)
        self._plot_topic_preferences(user_groups)
        
        print(f'用户画像构建完成，结果已保存到 {ADVANCED_OUTPUT_PATH}/')
        
        self.user_profiles = user_groups
        return user_groups
    
    def _classify_users(self, user_groups):
        def classify_user(row):
            comment_count = row['comment_count']
            avg_sentiment = row['avg_sentiment']
            avg_score = row['avg_score']
            dominant_topic = row['dominant_topic']
            topic_counts = row['topic_counts']
            
            segments = []
            descriptions = []
            
            if avg_sentiment >= 0.7 and avg_score >= 4.5:
                segments.append('高满意用户')
                descriptions.append('情感积极，评分高的满意用户')
            elif avg_sentiment <= 0.4 and avg_score <= 2.5:
                segments.append('低满意用户')
                descriptions.append('情感消极，评分低的不满意用户')
            elif avg_sentiment >= 0.6 and avg_score >= 4.0:
                segments.append('较满意用户')
                descriptions.append('整体评价较好的用户')
            elif avg_sentiment <= 0.45 and avg_score <= 3.0:
                segments.append('较不满意用户')
                descriptions.append('整体评价一般的用户')
            else:
                segments.append('中性用户')
                descriptions.append('评价中立的用户')
            
            if dominant_topic == '服务':
                segments.append('关注服务用户')
                descriptions.append('特别关注服务质量的用户')
            elif dominant_topic == '价格':
                segments.append('关注价格用户')
                descriptions.append('特别关注价格和性价比的用户')
            elif dominant_topic == '环境':
                segments.append('关注环境用户')
                descriptions.append('特别关注环境和周边的用户')
            elif dominant_topic == '设施':
                segments.append('关注设施用户')
                descriptions.append('特别关注设施和硬件的用户')
            elif dominant_topic == '卫生':
                segments.append('关注卫生用户')
                descriptions.append('特别关注卫生条件的用户')
            
            if comment_count >= 3:
                segments.append('活跃评论用户')
                descriptions.append('发表多条评论的活跃用户')
            
            return segments[0], '; '.join(descriptions)
        
        user_groups['user_segment'], user_groups['segment_description'] = zip(
            *user_groups.apply(classify_user, axis=1)
        )
        
        return user_groups
    
    def _plot_user_segments(self, user_groups):
        segment_counts = user_groups['user_segment'].value_counts()
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(segment_counts)))
        wedges, texts, autotexts = ax.pie(
            segment_counts.values, 
            labels=segment_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        ax.set_title('用户群体分布')
        
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/user_segments_pie.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('用户群体分布图已保存')
    
    def _plot_topic_preferences(self, user_groups):
        all_topics = []
        for topics in user_groups['all_topics']:
            all_topics.extend(topics)
        
        topic_counts = Counter(all_topics)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        topics_list = list(topic_counts.keys())
        counts_list = list(topic_counts.values())
        
        sorted_indices = np.argsort(counts_list)[::-1]
        topics_list = [topics_list[i] for i in sorted_indices]
        counts_list = [counts_list[i] for i in sorted_indices]
        
        bars = ax.bar(topics_list, counts_list, color=plt.cm.Paired(np.linspace(0, 1, len(topics_list))))
        
        ax.set_xlabel('主题')
        ax.set_ylabel('提及次数')
        ax.set_title('用户关注主题分布')
        plt.xticks(rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/topic_preferences.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('用户主题偏好图已保存')


class TopicCorrelationAnalyzer:
    def __init__(self, data):
        self.data = data.copy()
    
    def extract_topics_from_text(self, text):
        found_topics = set()
        text_lower = str(text).lower()
        for topic, keywords in topic_words_list.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_topics.add(topic)
                    break
        return found_topics
    
    def analyze_topic_correlation(self):
        print('开始主题关联分析...')
        ensure_output_dir()
        
        self.data['topics_set'] = self.data['content'].apply(self.extract_topics_from_text)
        
        topics_list = list(topic_words_list.keys())
        n_topics = len(topics_list)
        
        co_occurrence_matrix = np.zeros((n_topics, n_topics))
        topic_index = {topic: i for i, topic in enumerate(topics_list)}
        
        for topics in self.data['topics_set']:
            topics_list_row = list(topics)
            for i in range(len(topics_list_row)):
                for j in range(i, len(topics_list_row)):
                    t1 = topics_list_row[i]
                    t2 = topics_list_row[j]
                    idx1 = topic_index[t1]
                    idx2 = topic_index[t2]
                    co_occurrence_matrix[idx1][idx2] += 1
                    if idx1 != idx2:
                        co_occurrence_matrix[idx2][idx1] += 1
        
        topic_counts = np.diag(co_occurrence_matrix)
        correlation_matrix = np.zeros((n_topics, n_topics))
        
        for i in range(n_topics):
            for j in range(n_topics):
                if i == j:
                    correlation_matrix[i][j] = 1.0
                elif topic_counts[i] > 0 and topic_counts[j] > 0:
                    correlation_matrix[i][j] = co_occurrence_matrix[i][j] / min(topic_counts[i], topic_counts[j])
                else:
                    correlation_matrix[i][j] = 0
        
        self._plot_co_occurrence_heatmap(co_occurrence_matrix, topics_list)
        self._plot_correlation_heatmap(correlation_matrix, topics_list)
        
        co_occurrence_df = pd.DataFrame(co_occurrence_matrix, index=topics_list, columns=topics_list)
        co_occurrence_df.to_csv(
            f'{ADVANCED_OUTPUT_PATH}/topic_co_occurrence_matrix.csv',
            encoding='utf-8-sig'
        )
        
        correlation_df = pd.DataFrame(correlation_matrix, index=topics_list, columns=topics_list)
        correlation_df.to_csv(
            f'{ADVANCED_OUTPUT_PATH}/topic_correlation_matrix.csv',
            encoding='utf-8-sig'
        )
        
        self._generate_topic_relationships_report(co_occurrence_matrix, correlation_matrix, topics_list)
        
        print(f'主题关联分析完成，结果已保存到 {ADVANCED_OUTPUT_PATH}/')
        
        return co_occurrence_matrix, correlation_matrix
    
    def _plot_co_occurrence_heatmap(self, matrix, topics):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            matrix, 
            annot=True, 
            fmt='.0f',
            cmap='YlOrRd',
            xticklabels=topics,
            yticklabels=topics,
            ax=ax
        )
        
        ax.set_title('主题共现次数热力图')
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/topic_co_occurrence_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('主题共现热力图已保存')
    
    def _plot_correlation_heatmap(self, matrix, topics):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            matrix, 
            annot=True, 
            fmt='.2f',
            cmap='RdBu_r',
            vmin=-1,
            vmax=1,
            xticklabels=topics,
            yticklabels=topics,
            ax=ax
        )
        
        ax.set_title('主题关联度热力图')
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/topic_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('主题关联度热力图已保存')
    
    def _generate_topic_relationships_report(self, co_occurrence_matrix, correlation_matrix, topics):
        report_lines = [
            '主题关联分析报告',
            '='*50,
            '',
            '1. 主题共现分析（哪些主题经常一起出现）',
            '-'*50,
            ''
        ]
        
        relationships = []
        for i in range(len(topics)):
            for j in range(i+1, len(topics)):
                if co_occurrence_matrix[i][j] > 0:
                    relationships.append({
                        'topic1': topics[i],
                        'topic2': topics[j],
                        'co_occurrence': co_occurrence_matrix[i][j],
                        'correlation': correlation_matrix[i][j]
                    })
        
        relationships.sort(key=lambda x: x['co_occurrence'], reverse=True)
        
        for rel in relationships:
            report_lines.append(
                f"  - {rel['topic1']} 与 {rel['topic2']}:"
                f" 共现 {int(rel['co_occurrence'])} 次,"
                f" 关联度 {rel['correlation']:.2f}"
            )
        
        report_lines.extend([
            '',
            '2. 强关联主题对（关联度>0.3）',
            '-'*50,
            ''
        ])
        
        strong_relations = [r for r in relationships if r['correlation'] > 0.3]
        if strong_relations:
            for rel in strong_relations:
                report_lines.append(
                    f"  - {rel['topic1']} ↔ {rel['topic2']}:"
                    f" 关联度 {rel['correlation']:.2f}, 共现 {int(rel['co_occurrence'])} 次"
                )
        else:
            report_lines.append('  无强关联主题对')
        
        report_lines.extend([
            '',
            '3. 分析结论',
            '-'*50,
            ''
        ])
        
        if relationships:
            top_rel = relationships[0]
            report_lines.append(
                f"  - 最常同时出现的主题是：{top_rel['topic1']} 和 {top_rel['topic2']}"
                f"（共现 {int(top_rel['co_occurrence'])} 次）"
            )
        
        report_lines.append('')
        report_lines.append('='*50)
        report_lines.append(f'报告生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        
        with open(f'{ADVANCED_OUTPUT_PATH}/topic_correlation_report.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print('主题关联分析报告已保存')


class AnomalyDetector:
    def __init__(self, data):
        self.data = data.copy()
        self.anomalies = []
    
    def detect_anomalies(self):
        print('开始异常检测...')
        ensure_output_dir()
        
        self._detect_score_sentiment_inconsistency()
        self._detect_extreme_comments()
        self._detect_duplicate_comments()
        self._detect_suspicious_reviews()
        
        if self.anomalies:
            anomalies_df = pd.DataFrame(self.anomalies)
            anomalies_df.to_csv(
                f'{ADVANCED_OUTPUT_PATH}/anomaly_reviews.csv',
                index=False,
                encoding='utf-8-sig'
            )
            
            self._plot_anomaly_statistics()
            self._generate_anomaly_report()
        
        print(f'异常检测完成，共发现 {len(self.anomalies)} 条异常评论')
        print(f'结果已保存到 {ADVANCED_OUTPUT_PATH}/')
        
        return self.anomalies
    
    def _detect_score_sentiment_inconsistency(self):
        print('  检测评分与情感不一致...')
        
        for idx, row in self.data.iterrows():
            score = safe_float_convert(row['user_score'])
            sentiment = row['sentiment_score']
            content = row['content']
            user_name = row['user_name']
            
            high_score_low_sentiment = score >= 4.5 and sentiment <= 0.3
            low_score_high_sentiment = score <= 2.0 and sentiment >= 0.7
            
            if high_score_low_sentiment or low_score_high_sentiment:
                anomaly_type = '高分低情感' if high_score_low_sentiment else '低分高情感'
                
                self.anomalies.append({
                    'index': idx,
                    'user_name': user_name,
                    'anomaly_type': anomaly_type,
                    'severity': '高',
                    'user_score': score,
                    'sentiment_score': sentiment,
                    'content': content[:200] + '...' if len(str(content)) > 200 else content,
                    'description': f'评分{score}与情感得分{sentiment:.2f}明显不一致'
                })
    
    def _detect_extreme_comments(self):
        print('  检测极端评论...')
        
        for idx, row in self.data.iterrows():
            score = safe_float_convert(row['user_score'])
            sentiment = row['sentiment_score']
            content = str(row['content'])
            user_name = row['user_name']
            
            extreme_negative_words = ['垃圾', '恶心', '最差', '骗子', '再也不来', '投诉', '维权', '恶劣']
            extreme_positive_words = ['完美', '无与伦比', '最好', '绝佳', '顶级', '一生推', '必去']
            
            has_extreme_negative = any(word in content for word in extreme_negative_words)
            has_extreme_positive = any(word in content for word in extreme_positive_words)
            
            if has_extreme_negative and sentiment < 0.2:
                self.anomalies.append({
                    'index': idx,
                    'user_name': user_name,
                    'anomaly_type': '极端负面评论',
                    'severity': '中',
                    'user_score': score,
                    'sentiment_score': sentiment,
                    'content': content[:200] + '...' if len(content) > 200 else content,
                    'description': '评论包含极端负面词汇，情感倾向极低'
                })
            
            if has_extreme_positive and sentiment > 0.9:
                self.anomalies.append({
                    'index': idx,
                    'user_name': user_name,
                    'anomaly_type': '极端正面评论',
                    'severity': '低',
                    'user_score': score,
                    'sentiment_score': sentiment,
                    'content': content[:200] + '...' if len(content) > 200 else content,
                    'description': '评论包含极端正面词汇，情感倾向极高'
                })
    
    def _detect_duplicate_comments(self):
        print('  检测重复评论...')
        
        content_counts = Counter(self.data['content'].astype(str))
        duplicate_contents = {k: v for k, v in content_counts.items() if v > 1 and len(k) > 10}
        
        for content, count in duplicate_contents.items():
            matching_rows = self.data[self.data['content'].astype(str) == content]
            for idx, row in matching_rows.iterrows():
                self.anomalies.append({
                    'index': idx,
                    'user_name': row['user_name'],
                    'anomaly_type': '重复评论',
                    'severity': '中',
                    'user_score': float(row['user_score']),
                    'sentiment_score': row['sentiment_score'],
                    'content': content[:200] + '...' if len(content) > 200 else content,
                    'description': f'该内容重复出现 {count} 次'
                })
    
    def _detect_suspicious_reviews(self):
        print('  检测疑似刷评...')
        
        user_comment_counts = self.data['user_name'].value_counts()
        
        for user_name, count in user_comment_counts.items():
            if count >= 3:
                user_comments = self.data[self.data['user_name'] == user_name]
                
                avg_score = user_comments['user_score'].mean()
                avg_sentiment = user_comments['sentiment_score'].mean()
                
                all_max_score = (user_comments['user_score'] == 5.0).all()
                all_min_score = (user_comments['user_score'] <= 1.0).all()
                
                if all_max_score and avg_sentiment > 0.9:
                    for idx, row in user_comments.iterrows():
                        self.anomalies.append({
                            'index': idx,
                            'user_name': user_name,
                            'anomaly_type': '疑似刷好评',
                            'severity': '高',
                            'user_score': row['user_score'],
                            'sentiment_score': row['sentiment_score'],
                            'content': str(row['content'])[:200] + '...' if len(str(row['content'])) > 200 else str(row['content']),
                            'description': f'用户{user_name}发表{count}条评论，全部为满分且情感极高，疑似刷好评'
                        })
                
                if all_min_score and avg_sentiment < 0.2:
                    for idx, row in user_comments.iterrows():
                        self.anomalies.append({
                            'index': idx,
                            'user_name': user_name,
                            'anomaly_type': '疑似恶意差评',
                            'severity': '高',
                            'user_score': row['user_score'],
                            'sentiment_score': row['sentiment_score'],
                            'content': str(row['content'])[:200] + '...' if len(str(row['content'])) > 200 else str(row['content']),
                            'description': f'用户{user_name}发表{count}条评论，全部为低分且情感极低，疑似恶意差评'
                        })
    
    def _plot_anomaly_statistics(self):
        if not self.anomalies:
            return
        
        anomalies_df = pd.DataFrame(self.anomalies)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        anomaly_type_counts = anomalies_df['anomaly_type'].value_counts()
        axes[0, 0].bar(anomaly_type_counts.index, anomaly_type_counts.values, 
                       color=plt.cm.Paired(np.linspace(0, 1, len(anomaly_type_counts))))
        axes[0, 0].set_title('异常类型分布')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        severity_counts = anomalies_df['severity'].value_counts()
        axes[0, 1].pie(severity_counts.values, labels=severity_counts.index, autopct='%1.1f%%')
        axes[0, 1].set_title('异常严重程度分布')
        
        if 'user_score' in anomalies_df.columns and 'sentiment_score' in anomalies_df.columns:
            high_conflict = anomalies_df[anomalies_df['anomaly_type'].isin(['高分低情感', '低分高情感'])]
            if len(high_conflict) > 0:
                axes[1, 0].scatter(high_conflict['user_score'], high_conflict['sentiment_score'], 
                                   c='red', alpha=0.6, s=100)
                axes[1, 0].set_xlabel('用户评分')
                axes[1, 0].set_ylabel('情感得分')
                axes[1, 0].set_title('评分与情感不一致分布')
                axes[1, 0].set_xlim(0, 5.5)
                axes[1, 0].set_ylim(0, 1)
        
        axes[1, 1].text(0.1, 0.9, f'总异常数: {len(self.anomalies)}', fontsize=12)
        axes[1, 1].text(0.1, 0.7, f'高严重异常: {len(anomalies_df[anomalies_df["severity"]=="高"])}', fontsize=12)
        axes[1, 1].text(0.1, 0.5, f'中严重异常: {len(anomalies_df[anomalies_df["severity"]=="中"])}', fontsize=12)
        axes[1, 1].text(0.1, 0.3, f'低严重异常: {len(anomalies_df[anomalies_df["severity"]=="低"])}', fontsize=12)
        axes[1, 1].set_title('异常统计概览')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{ADVANCED_OUTPUT_PATH}/anomaly_statistics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('异常检测统计图已保存')
    
    def _generate_anomaly_report(self):
        if not self.anomalies:
            return
        
        anomalies_df = pd.DataFrame(self.anomalies)
        
        report_lines = [
            '异常检测报告',
            '='*60,
            '',
            f'报告生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
            f'总检测评论数: {len(self.data)}',
            f'发现异常数: {len(self.anomalies)}',
            '',
            '='*60,
            '',
            '1. 异常类型统计',
            '-'*40,
            ''
        ]
        
        type_counts = anomalies_df['anomaly_type'].value_counts()
        for anomaly_type, count in type_counts.items():
            report_lines.append(f'  - {anomaly_type}: {count} 条')
        
        report_lines.extend([
            '',
            '2. 严重程度统计',
            '-'*40,
            ''
        ])
        
        severity_counts = anomalies_df['severity'].value_counts()
        for severity, count in severity_counts.items():
            report_lines.append(f'  - {severity}级: {count} 条')
        
        report_lines.extend([
            '',
            '3. 高严重异常详情（前20条）',
            '-'*40,
            ''
        ])
        
        high_severity = anomalies_df[anomalies_df['severity'] == '高'].head(20)
        for idx, row in high_severity.iterrows():
            report_lines.append(f"  [{idx+1}] 用户: {row['user_name']}")
            report_lines.append(f"      类型: {row['anomaly_type']}")
            report_lines.append(f"      评分: {row['user_score']}, 情感: {row['sentiment_score']:.2f}")
            report_lines.append(f"      说明: {row['description']}")
            report_lines.append(f"      内容: {row['content']}")
            report_lines.append('')
        
        report_lines.extend([
            '',
            '4. 建议措施',
            '-'*40,
            '',
            '  - 对于"评分与情感不一致"的评论，建议人工复核，可能存在用户误操作或特殊情况',
            '  - 对于"疑似刷好评/恶意差评"，建议关注相关用户账号，评估是否需要进一步处理',
            '  - 对于"重复评论"，可能是系统问题或用户重复提交，建议排查',
            '  - 对于"极端评论"，可作为重点关注内容，了解用户真实反馈',
            '',
            '='*60
        ])
        
        with open(f'{ADVANCED_OUTPUT_PATH}/anomaly_detection_report.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print('异常检测报告已保存')


def run_all_advanced_analysis():
    print('='*60)
    print('开始执行增强分析模块')
    print('='*60)
    print()
    
    trend_analyzer = SentimentTrendAnalyzer()
    data_with_sentiment = trend_analyzer.analyze_sentiment_trend()
    print()
    
    user_profiler = UserProfiler(data_with_sentiment)
    user_profiler.build_user_profiles()
    print()
    
    topic_analyzer = TopicCorrelationAnalyzer(data_with_sentiment)
    topic_analyzer.analyze_topic_correlation()
    print()
    
    anomaly_detector = AnomalyDetector(data_with_sentiment)
    anomaly_detector.detect_anomalies()
    print()
    
    print('='*60)
    print('所有增强分析模块执行完成！')
    print(f'所有结果已保存到: {ADVANCED_OUTPUT_PATH}/')
    print('='*60)


if __name__ == '__main__':
    run_all_advanced_analysis()
