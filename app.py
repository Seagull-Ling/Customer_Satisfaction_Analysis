# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os
import sys
from collections import Counter
import jieba
import jieba.posseg as pseg
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

st.set_page_config(
    page_title="客户满意度分析系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

from setting import (
    n_features, topic_words_list, maxlen, max_words,
    embedding_dim, train_method, sa_model_path_m, tokenize_path
)

NEW_VECTORIZER_PATH = 'model_saved/tfidf_vectorizer.pkl'
NEW_MODEL_PATH = 'model_saved/sentiment_model.pkl'

@st.cache_resource
def load_sa_model():
    try:
        from simple_sentiment_model import SimpleSentimentModel
        model = SimpleSentimentModel()
        
        if os.path.exists(NEW_VECTORIZER_PATH) and os.path.exists(NEW_MODEL_PATH):
            model.load(NEW_VECTORIZER_PATH, NEW_MODEL_PATH)
            return model
        else:
            return None
    except Exception as e:
        st.warning(f"情感分析模型加载失败: {str(e)}")
        return None

def train_sa_model():
    try:
        from simple_sentiment_model import SimpleSentimentModel
        
        model = SimpleSentimentModel()
        results = model.train()
        model.save(NEW_VECTORIZER_PATH, NEW_MODEL_PATH)
        
        return {
            'success': True,
            'sample_count': results['total_samples'],
            'train_samples': results['train_samples'],
            'test_samples': results['test_samples'],
            'accuracy': results['accuracy'],
            'model_path': NEW_MODEL_PATH,
            'vectorizer_path': NEW_VECTORIZER_PATH
        }
    except Exception as e:
        import traceback
        return {'success': False, 'error': str(e), 'traceback': traceback.format_exc()}

def predict_sentiment(model, texts):
    if model is None:
        return None
    try:
        predictions = model.predict(texts)
        return predictions
    except Exception as e:
        st.error(f"情感预测出错: {str(e)}")
        return None

def clean_text(text):
    if pd.isna(text) or text is None:
        return ""
    return str(text).strip()

def get_text_length(text):
    if pd.isna(text) or text is None:
        return 0
    return len(str(text).strip())

def get_n_filter(sentence_list):
    n_filter_list = []
    for sentence_ in sentence_list:
        n_filter = []
        if pd.isna(sentence_) or sentence_ is None:
            n_filter_list.append(n_filter)
            continue
        words = pseg.cut(str(sentence_))
        for word, flag in words:
            if 'n' in flag and len(word) > 1:
                n_filter.append(word)
        n_filter_list.append(n_filter)
    return n_filter_list

def find_topics_by_keywords(text, topic_words):
    found_topics = []
    if pd.isna(text) or text is None:
        return found_topics
    text_lower = str(text).lower()
    for topic, keywords in topic_words.items():
        for kw in keywords:
            if kw in text_lower:
                found_topics.append(topic)
                break
    return found_topics

def train_lda_sklearn(texts, n_topics=5, n_features=1000):
    processed_texts = []
    for text in texts:
        if isinstance(text, list):
            processed_texts.append(' '.join(text))
        else:
            words = list(jieba.cut(str(text)))
            processed_texts.append(' '.join([w for w in words if len(w) > 1]))
    
    tf_vectorizer = CountVectorizer(
        max_features=n_features,
        max_df=0.95,
        min_df=2
    )
    tf = tf_vectorizer.fit_transform(processed_texts)
    
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=10,
        learning_method='online',
        random_state=42
    )
    lda.fit(tf)
    
    return lda, tf_vectorizer, tf

def get_lda_topics(model, feature_names, n_top_words=15):
    topics = []
    for topic_idx, topic in enumerate(model.components_):
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        topics.append({
            'topic_id': topic_idx,
            'keywords': list(zip(top_features, weights))
        })
    return topics

def analyze_sentiment_distribution(sentiment_scores):
    if sentiment_scores is None:
        return None
    
    sentiments = []
    for score in sentiment_scores:
        if score[1] >= 0.6:
            sentiments.append('正面')
        elif score[1] <= 0.4:
            sentiments.append('负面')
        else:
            sentiments.append('中性')
    
    return pd.Series(sentiments).value_counts()

def get_sample_comments(df, sentiment_col, sentiment_type, n_samples=5):
    mask = df[sentiment_col] == sentiment_type
    samples = df[mask].head(n_samples)
    return samples

def main():
    st.title("📊 客户满意度分析系统")
    st.sidebar.title("导航菜单")
    
    page = st.sidebar.radio(
        "选择页面",
        ["🏠 首页", "📁 数据上传", "📈 数据概览", "❤️ 情感分析", "📋 主题分析", "📊 可视化仪表板", "🤖 模型训练", "⚡ 实时分析"]
    )
    
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'text_column' not in st.session_state:
        st.session_state.text_column = None
    if 'sentiment_results' not in st.session_state:
        st.session_state.sentiment_results = None
    if 'topic_results' not in st.session_state:
        st.session_state.topic_results = None
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    
    sa_model = load_sa_model()
    if sa_model is not None:
        st.session_state.model_trained = True
    
    if page == "🏠 首页":
        show_homepage()
    
    elif page == "📁 数据上传":
        show_data_upload()
    
    elif page == "📈 数据概览":
        show_data_overview()
    
    elif page == "❤️ 情感分析":
        show_sentiment_analysis(sa_model)
    
    elif page == "📋 主题分析":
        show_topic_analysis()
    
    elif page == "📊 可视化仪表板":
        show_dashboard(sa_model)
    
    elif page == "🤖 模型训练":
        show_model_training()
    
    elif page == "⚡ 实时分析":
        show_real_time_analysis(sa_model)

def show_homepage():
    st.markdown("""
    ## 欢迎使用客户满意度分析系统
    
    这是一个基于 Streamlit 的客户满意度分析平台，可以帮助您：
    
    ### 主要功能
    - **📁 数据上传**: 支持使用项目自带数据或上传新的 CSV 文件
    - **📈 数据概览**: 快速了解数据的基本情况
    - **❤️ 情感分析**: 分析评论的情感倾向（正面/负面/中性）
    - **📋 主题分析**: 发现评论中的主要话题
    - **📊 可视化仪表板**: 多维度展示分析结果
    - **🤖 模型训练**: 训练自定义的情感分析模型
    - **⚡ 实时分析**: 上传新数据，立即获得分析结果
    
    ### 开始使用
    1. 从左侧菜单选择「数据上传」
    2. 选择使用自带数据或上传新文件
    3. 选择评论内容所在的列
    4. 开始分析！
    """)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("💡 支持 CSV 格式文件上传")
    with col2:
        st.warning("⚠️ 模型需要先训练才能使用")
    with col3:
        st.success("✅ 分析结果实时展示")

def show_data_upload():
    st.header("📁 数据上传")
    
    data_source = st.radio(
        "选择数据源",
        ["使用项目自带数据", "上传新的 CSV 文件"],
        horizontal=True
    )
    
    if data_source == "使用项目自带数据":
        default_data = st.selectbox(
            "选择自带数据文件",
            ["xiecheng_ugc.csv (携程用户评论)", "label_comment.csv (带标签评论数据)"]
        )
        
        if default_data.startswith("xiecheng_ugc.csv"):
            file_path = "data/xiecheng_ugc.csv"
        else:
            file_path = "data/label_comment.csv"
        
        if st.button("加载数据"):
            try:
                df = pd.read_csv(file_path)
                st.session_state.data = df
                st.session_state.text_column = None
                st.session_state.sentiment_results = None
                st.session_state.topic_results = None
                st.success(f"✓ 成功加载 {len(df)} 条数据")
                st.dataframe(df.head())
            except Exception as e:
                st.error(f"加载数据失败: {str(e)}")
    
    else:
        uploaded_file = st.file_uploader("上传 CSV 文件", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.data = df
                st.session_state.text_column = None
                st.session_state.sentiment_results = None
                st.session_state.topic_results = None
                st.success(f"✓ 成功加载 {len(df)} 条数据")
                st.dataframe(df.head())
            except Exception as e:
                st.error(f"解析文件失败: {str(e)}")
    
    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader("选择评论内容列")
        
        df = st.session_state.data
        columns = df.columns.tolist()
        
        likely_text_columns = [col for col in columns if any(
            kw in col.lower() for kw in ['content', 'text', '评论', '内容', 'comment', 'review']
        )]
        
        if likely_text_columns:
            default_col = likely_text_columns[0]
        else:
            default_col = columns[0] if columns else None
        
        text_col = st.selectbox(
            "请选择包含评论内容的列",
            columns,
            index=columns.index(default_col) if default_col in columns else 0
        )
        
        if st.button("确认选择"):
            st.session_state.text_column = text_col
            st.session_state.data['cleaned_text'] = st.session_state.data[text_col].apply(clean_text)
            st.session_state.data['text_length'] = st.session_state.data['cleaned_text'].apply(get_text_length)
            
            st.success(f"✓ 已选择 [{text_col}] 作为评论内容列")
            
            sample_texts = st.session_state.data[text_col].head(3).tolist()
            st.markdown("**示例评论:**")
            for i, text in enumerate(sample_texts, 1):
                st.write(f"{i}. {str(text)[:100]}...")

def show_data_overview():
    st.header("📈 数据概览")
    
    if st.session_state.data is None:
        st.warning("请先在「数据上传」页面加载数据")
        return
    
    df = st.session_state.data
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总评论数", f"{len(df)}")
    with col2:
        if st.session_state.text_column:
            non_empty = df['cleaned_text'].apply(lambda x: len(x) > 0).sum()
            st.metric("有效评论数", f"{non_empty}")
        else:
            st.metric("有效评论数", "未选择")
    with col3:
        if st.session_state.text_column:
            avg_length = int(df['text_length'].mean())
            st.metric("平均评论长度", f"{avg_length} 字")
        else:
            st.metric("平均评论长度", "未选择")
    with col4:
        if st.session_state.text_column:
            max_length = int(df['text_length'].max())
            st.metric("最长评论长度", f"{max_length} 字")
        else:
            st.metric("最长评论长度", "未选择")
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📊 数据统计", "📋 数据样例", "📝 字段信息"])
    
    with tab1:
        if st.session_state.text_column:
            st.subheader("评论长度分布")
            
            fig, ax = plt.subplots(figsize=(10, 5))
            df['text_length'].hist(bins=30, ax=ax, color='skyblue', edgecolor='black')
            ax.set_xlabel('评论长度（字）')
            ax.set_ylabel('评论数量')
            ax.set_title('评论长度分布图')
            st.pyplot(fig)
            
            st.markdown("---")
            st.subheader("长度统计")
            
            length_stats = df['text_length'].describe()
            st.dataframe(pd.DataFrame(length_stats).T)
    
    with tab2:
        st.subheader("数据样例（前10条）")
        st.dataframe(df.head(10))
    
    with tab3:
        st.subheader("字段信息")
        
        col_info = pd.DataFrame({
            '字段名': df.columns,
            '数据类型': df.dtypes.astype(str).tolist(),
            '非空值数量': df.notna().sum().tolist(),
            '唯一值数量': df.nunique().tolist()
        })
        st.dataframe(col_info)

def show_sentiment_analysis(sa_model):
    st.header("❤️ 情感分析")
    
    if st.session_state.data is None:
        st.warning("请先在「数据上传」页面加载数据")
        return
    
    if st.session_state.text_column is None:
        st.warning("请先在「数据上传」页面选择评论内容列")
        return
    
    if sa_model is None:
        st.error("情感分析模型未加载，请先在「模型训练」页面训练模型")
        return
    
    df = st.session_state.data
    
    if st.session_state.sentiment_results is None:
        if st.button("开始情感分析", type="primary"):
            with st.spinner("正在进行情感分析..."):
                texts = df['cleaned_text'].tolist()
                predictions = predict_sentiment(sa_model, texts)
                
                if predictions is not None:
                    df['sentiment_score'] = [p[1] for p in predictions]
                    
                    def categorize_sentiment(score):
                        if score >= 0.6:
                            return '正面'
                        elif score <= 0.4:
                            return '负面'
                        else:
                            return '中性'
                    
                    df['sentiment_category'] = df['sentiment_score'].apply(categorize_sentiment)
                    st.session_state.sentiment_results = df
                    st.session_state.data = df
                    st.success("✓ 情感分析完成！")
    
    if st.session_state.sentiment_results is not None:
        df = st.session_state.sentiment_results
        
        col1, col2, col3 = st.columns(3)
        sentiment_counts = df['sentiment_category'].value_counts()
        
        with col1:
            positive = sentiment_counts.get('正面', 0)
            st.metric("正面评论", f"{positive}", f"{positive/len(df)*100:.1f}%")
        with col2:
            neutral = sentiment_counts.get('中性', 0)
            st.metric("中性评论", f"{neutral}", f"{neutral/len(df)*100:.1f}%")
        with col3:
            negative = sentiment_counts.get('负面', 0)
            st.metric("负面评论", f"{negative}", f"{negative/len(df)*100:.1f}%")
        
        st.markdown("---")
        
        tab1, tab2, tab3 = st.tabs(["📊 情感分布", "💬 评论样例", "📈 分数分布"])
        
        with tab1:
            col_fig1, col_fig2 = st.columns(2)
            
            with col_fig1:
                fig, ax = plt.subplots(figsize=(8, 6))
                colors = ['#2ecc71', '#3498db', '#e74c3c']
                sentiment_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax, colors=colors, startangle=90)
                ax.set_ylabel('')
                ax.set_title('情感倾向分布')
                st.pyplot(fig)
            
            with col_fig2:
                fig, ax = plt.subplots(figsize=(8, 6))
                sentiment_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='black')
                ax.set_xlabel('情感类别')
                ax.set_ylabel('评论数量')
                ax.set_title('情感倾向柱状图')
                plt.xticks(rotation=0)
                st.pyplot(fig)
        
        with tab2:
            st.subheader("各情感类别的评论样例")
            
            sentiment_types = ['正面', '中性', '负面']
            for sent_type in sentiment_types:
                st.markdown(f"**{sent_type}评论**")
                samples = get_sample_comments(df, 'sentiment_category', sent_type, n_samples=3)
                
                if len(samples) > 0:
                    for idx, row in enumerate(samples.iterrows(), 1):
                        i, data = row
                        text = str(data['cleaned_text'])[:200]
                        score = data['sentiment_score']
                        st.write(f"{idx}. {text}... (情感分数: {score:.3f})")
                else:
                    st.write("暂无该类别的评论")
                st.markdown("---")
        
        with tab3:
            st.subheader("情感分数分布")
            
            fig, ax = plt.subplots(figsize=(12, 6))
            df['sentiment_score'].hist(bins=50, ax=ax, color='purple', alpha=0.7, edgecolor='black')
            ax.axvline(x=0.4, color='red', linestyle='--', label='负面阈值 (0.4)')
            ax.axvline(x=0.6, color='green', linestyle='--', label='正面阈值 (0.6)')
            ax.set_xlabel('情感分数（越接近1越正面）')
            ax.set_ylabel('评论数量')
            ax.set_title('情感分数分布图')
            ax.legend()
            st.pyplot(fig)
            
            st.subheader("情感分数统计")
            score_stats = df['sentiment_score'].describe()
            st.dataframe(pd.DataFrame(score_stats).T)

def show_topic_analysis():
    st.header("📋 主题分析")
    
    if st.session_state.data is None:
        st.warning("请先在「数据上传」页面加载数据")
        return
    
    if st.session_state.text_column is None:
        st.warning("请先在「数据上传」页面选择评论内容列")
        return
    
    df = st.session_state.data
    
    analysis_method = st.radio(
        "选择主题分析方法",
        ["基于关键词词典", "LDA 主题模型"],
        horizontal=True
    )
    
    if analysis_method == "基于关键词词典":
        st.subheader("基于关键词词典的主题分析")
        
        st.markdown("**使用的主题关键词词典:**")
        for topic, keywords in topic_words_list.items():
            st.write(f"- **{topic}**: {', '.join(keywords)}")
        
        if st.button("开始主题分析（基于词典）", type="primary"):
            with st.spinner("正在进行主题分析..."):
                df['topics'] = df['cleaned_text'].apply(
                    lambda x: find_topics_by_keywords(x, topic_words_list)
                )
                df['topic_count'] = df['topics'].apply(len)
                
                all_topics = []
                for topics in df['topics']:
                    all_topics.extend(topics)
                
                topic_counter = Counter(all_topics)
                st.session_state.topic_results = {
                    'method': 'dictionary',
                    'topic_counter': topic_counter,
                    'df': df.copy()
                }
                st.session_state.data = df
                st.success("✓ 主题分析完成！")
        
        if st.session_state.topic_results and st.session_state.topic_results['method'] == 'dictionary':
            results = st.session_state.topic_results
            topic_counter = results['topic_counter']
            df_topics = results['df']
            
            st.markdown("---")
            st.subheader("主题分布统计")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 6))
                topics_list = list(topic_counter.keys())
                counts = list(topic_counter.values())
                
                y_pos = np.arange(len(topics_list))
                ax.barh(y_pos, counts, color='skyblue', edgecolor='black')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(topics_list)
                ax.invert_yaxis()
                ax.set_xlabel('评论数量')
                ax.set_title('各主题评论数量')
                st.pyplot(fig)
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = plt.cm.Set3(np.linspace(0, 1, len(topics_list)))
                ax.pie(counts, labels=topics_list, autopct='%1.1f%%', colors=colors, startangle=90)
                ax.set_title('主题分布饼图')
                st.pyplot(fig)
            
            st.markdown("---")
            st.subheader("各主题评论样例")
            
            for topic in topic_words_list.keys():
                if topic_counter.get(topic, 0) > 0:
                    with st.expander(f"**{topic}** (共 {topic_counter[topic]} 条评论)"):
                        mask = df_topics['topics'].apply(lambda x: topic in x)
                        samples = df_topics[mask].head(5)
                        
                        for idx, row in enumerate(samples.iterrows(), 1):
                            i, data = row
                            text = str(data['cleaned_text'])[:200]
                            st.write(f"{idx}. {text}...")
    
    else:
        st.subheader("LDA 主题模型分析")
        
        max_topics = st.slider("主题数量", min_value=2, max_value=15, value=5)
        n_top_words = st.slider("每个主题显示关键词数量", min_value=5, max_value=30, value=15)
        
        if st.button("开始 LDA 主题分析", type="primary"):
            with st.spinner("正在进行分词和主题分析..."):
                texts = df['cleaned_text'].tolist()
                
                lda_model, tf_vectorizer, tf = train_lda_sklearn(
                    texts, n_topics=max_topics, n_features=n_features
                )
                
                feature_names = tf_vectorizer.get_feature_names()
                topics = get_lda_topics(lda_model, feature_names, n_top_words=n_top_words)
                
                st.session_state.topic_results = {
                    'method': 'lda',
                    'model': lda_model,
                    'vectorizer': tf_vectorizer,
                    'topics': topics,
                    'n_topics': max_topics
                }
                
                st.success("✓ LDA 模型训练完成！")
        
        if st.session_state.topic_results and st.session_state.topic_results['method'] == 'lda':
            results = st.session_state.topic_results
            topics = results['topics']
            
            st.markdown("---")
            st.subheader("发现的主题及关键词")
            
            for topic in topics:
                with st.expander(f"**主题 {topic['topic_id'] + 1}**"):
                    keywords = [f"{kw} ({w:.3f})" for kw, w in topic['keywords']]
                    st.write("关键词: " + ", ".join(keywords))
            
            st.markdown("---")
            st.subheader("主题关键词可视化")
            
            all_keywords = {}
            for topic in topics:
                for kw, w in topic['keywords']:
                    if kw in all_keywords:
                        all_keywords[kw] += w
                    else:
                        all_keywords[kw] = w
            
            if all_keywords:
                sorted_keywords = sorted(all_keywords.items(), key=lambda x: x[1], reverse=True)[:30]
                words, weights = zip(*sorted_keywords)
                
                fig, ax = plt.subplots(figsize=(12, 8))
                y_pos = np.arange(len(words))
                ax.barh(y_pos, weights, color='skyblue', edgecolor='black')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(words)
                ax.invert_yaxis()
                ax.set_xlabel('权重')
                ax.set_title('高频关键词分布（按权重）')
                st.pyplot(fig)

def show_dashboard(sa_model):
    st.header("📊 可视化仪表板")
    
    if st.session_state.data is None:
        st.warning("请先在「数据上传」页面加载数据")
        return
    
    if st.session_state.text_column is None:
        st.warning("请先在「数据上传」页面选择评论内容列")
        return
    
    df = st.session_state.data
    
    has_sentiment = st.session_state.sentiment_results is not None
    has_topic = st.session_state.topic_results is not None
    
    if not has_sentiment and sa_model is not None:
        if st.button("先进行情感分析", type="primary"):
            with st.spinner("正在进行情感分析..."):
                texts = df['cleaned_text'].tolist()
                predictions = predict_sentiment(sa_model, texts)
                
                if predictions is not None:
                    df['sentiment_score'] = [p[1] for p in predictions]
                    
                    def categorize_sentiment(score):
                        if score >= 0.6:
                            return '正面'
                        elif score <= 0.4:
                            return '负面'
                        else:
                            return '中性'
                    
                    df['sentiment_category'] = df['sentiment_score'].apply(categorize_sentiment)
                    st.session_state.sentiment_results = df
                    st.session_state.data = df
                    has_sentiment = True
                    st.rerun()
    
    st.markdown("### 📈 核心指标")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("总评论数", f"{len(df)}")
    with col2:
        avg_length = int(df['text_length'].mean()) if 'text_length' in df.columns else 0
        st.metric("平均评论长度", f"{avg_length} 字")
    with col3:
        if has_sentiment:
            sent_df = st.session_state.sentiment_results
            avg_score = sent_df['sentiment_score'].mean()
            st.metric("平均情感分数", f"{avg_score:.3f}")
        else:
            st.metric("平均情感分数", "待分析")
    with col4:
        if has_sentiment:
            sent_df = st.session_state.sentiment_results
            positive_rate = (sent_df['sentiment_category'] == '正面').sum() / len(sent_df) * 100
            st.metric("正面评论率", f"{positive_rate:.1f}%")
        else:
            st.metric("正面评论率", "待分析")
    
    st.markdown("---")
    
    if has_sentiment:
        sent_df = st.session_state.sentiment_results
        
        tab1, tab2, tab3 = st.tabs(["🎭 情感分析", "📋 主题分析", "📊 交叉分析"])
        
        with tab1:
            col_fig1, col_fig2 = st.columns(2)
            
            with col_fig1:
                st.subheader("情感分布饼图")
                fig, ax = plt.subplots(figsize=(8, 6))
                sentiment_counts = sent_df['sentiment_category'].value_counts()
                colors = ['#2ecc71', '#3498db', '#e74c3c']
                sentiment_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax, colors=colors, startangle=90)
                ax.set_ylabel('')
                st.pyplot(fig)
            
            with col_fig2:
                st.subheader("情感分数分布")
                fig, ax = plt.subplots(figsize=(8, 6))
                sent_df['sentiment_score'].hist(bins=50, ax=ax, color='purple', alpha=0.7, edgecolor='black')
                ax.axvline(x=0.4, color='red', linestyle='--', label='负面阈值')
                ax.axvline(x=0.6, color='green', linestyle='--', label='正面阈值')
                ax.set_xlabel('情感分数')
                ax.set_ylabel('评论数量')
                ax.legend()
                st.pyplot(fig)
            
            st.subheader("评论长度与情感的关系")
            fig, ax = plt.subplots(figsize=(10, 6))
            for sent_type, color in zip(['正面', '中性', '负面'], ['#2ecc71', '#3498db', '#e74c3c']):
                mask = sent_df['sentiment_category'] == sent_type
                if mask.sum() > 0:
                    sent_df[mask]['text_length'].hist(bins=30, ax=ax, alpha=0.5, label=sent_type, color=color, edgecolor='black')
            ax.set_xlabel('评论长度')
            ax.set_ylabel('评论数量')
            ax.set_title('不同情感类别的评论长度分布')
            ax.legend()
            st.pyplot(fig)
        
        with tab2:
            if has_topic and st.session_state.topic_results['method'] == 'dictionary':
                topic_results = st.session_state.topic_results
                topic_counter = topic_results['topic_counter']
                
                st.subheader("主题分布")
                col_t1, col_t2 = st.columns(2)
                
                with col_t1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    topics_list = list(topic_counter.keys())
                    counts = list(topic_counter.values())
                    y_pos = np.arange(len(topics_list))
                    ax.barh(y_pos, counts, color='skyblue', edgecolor='black')
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(topics_list)
                    ax.invert_yaxis()
                    ax.set_xlabel('评论数量')
                    ax.set_title('各主题评论数量')
                    st.pyplot(fig)
                
                with col_t2:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = plt.cm.Set3(np.linspace(0, 1, len(topics_list)))
                    ax.pie(counts, labels=topics_list, autopct='%1.1f%%', colors=colors, startangle=90)
                    ax.set_title('主题分布饼图')
                    st.pyplot(fig)
                
                all_words = []
                for text in df['cleaned_text'].tolist():
                    words = list(jieba.cut(text))
                    all_words.extend([w for w in words if len(w) > 1])
                
                word_freq = Counter(all_words)
                if word_freq:
                    st.subheader("高频词统计")
                    top_words = word_freq.most_common(30)
                    words, counts = zip(*top_words)
                    
                    fig, ax = plt.subplots(figsize=(12, 8))
                    y_pos = np.arange(len(words))
                    ax.barh(y_pos, counts, color='skyblue', edgecolor='black')
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(words)
                    ax.invert_yaxis()
                    ax.set_xlabel('出现次数')
                    ax.set_title('高频词分布（Top 30）')
                    st.pyplot(fig)
            else:
                st.info("请先在「主题分析」页面完成基于词典的主题分析")
        
        with tab3:
            if has_topic and st.session_state.topic_results['method'] == 'dictionary':
                topic_df = st.session_state.topic_results['df']
                merged_df = pd.merge(
                    sent_df, 
                    topic_df[['topics']], 
                    left_index=True, 
                    right_index=True,
                    how='left'
                )
                
                st.subheader("主题-情感交叉分析")
                
                cross_data = []
                for topic in topic_words_list.keys():
                    mask = merged_df['topics'].apply(lambda x: topic in x if isinstance(x, list) else False)
                    if mask.sum() > 0:
                        topic_subset = merged_df[mask]
                        sentiment_dist = topic_subset['sentiment_category'].value_counts()
                        cross_data.append({
                            '主题': topic,
                            '正面': sentiment_dist.get('正面', 0),
                            '中性': sentiment_dist.get('中性', 0),
                            '负面': sentiment_dist.get('负面', 0),
                            '总计': mask.sum()
                        })
                
                if cross_data:
                    cross_df = pd.DataFrame(cross_data)
                    st.dataframe(cross_df)
                    
                    fig, ax = plt.subplots(figsize=(12, 8))
                    
                    topics = cross_df['主题'].tolist()
                    x = np.arange(len(topics))
                    width = 0.25
                    
                    ax.bar(x - width, cross_df['正面'], width, label='正面', color='#2ecc71', edgecolor='black')
                    ax.bar(x, cross_df['中性'], width, label='中性', color='#3498db', edgecolor='black')
                    ax.bar(x + width, cross_df['负面'], width, label='负面', color='#e74c3c', edgecolor='black')
                    
                    ax.set_xlabel('主题')
                    ax.set_ylabel('评论数量')
                    ax.set_title('各主题情感分布对比')
                    ax.set_xticks(x)
                    ax.set_xticklabels(topics, rotation=45, ha='right')
                    ax.legend()
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    st.subheader("负面问题分析")
                    st.markdown("**各主题负面评论占比:**")
                    
                    negative_rates = []
                    for idx, row in cross_df.iterrows():
                        if row['总计'] > 0:
                            neg_rate = row['负面'] / row['总计'] * 100
                            negative_rates.append({
                                '主题': row['主题'],
                                '负面率': f"{neg_rate:.1f}%",
                                '负面数量': row['负面'],
                                '总数量': row['总计']
                            })
                    
                    neg_rate_df = pd.DataFrame(negative_rates)
                    st.dataframe(neg_rate_df)
                else:
                    st.info("没有足够的数据进行交叉分析")
            else:
                st.info("请先完成基于词典的主题分析和情感分析")
    else:
        st.warning("请先进行情感分析以查看完整的仪表板")

def show_model_training():
    st.header("🤖 模型训练")
    
    model_exists = os.path.exists(NEW_MODEL_PATH)
    vectorizer_exists = os.path.exists(NEW_VECTORIZER_PATH)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("模型文件状态", "✅ 存在" if model_exists else "❌ 不存在")
    with col2:
        st.metric("Vectorizer 文件状态", "✅ 存在" if vectorizer_exists else "❌ 不存在")
    
    st.markdown("---")
    
    st.subheader("训练数据信息")
    train_data_path = 'data/label_comment.csv'
    
    if os.path.exists(train_data_path):
        train_df = pd.read_csv(train_data_path)
        st.write(f"训练数据样本数: {len(train_df)}")
        st.write(f"字段: {', '.join(train_df.columns.tolist())}")
        
        label_dist = train_df['label'].value_counts()
        st.write("标签分布:")
        st.dataframe(pd.DataFrame({
            '标签': ['正面' if l == 1 else '负面' for l in label_dist.index],
            '数量': label_dist.values,
            '占比': [f"{v/len(train_df)*100:.1f}%" for v in label_dist.values]
        }))
        
        st.markdown("**训练数据样例:**")
        st.dataframe(train_df.head())
    else:
        st.error(f"训练数据文件不存在: {train_data_path}")
    
    st.markdown("---")
    
    st.subheader("模型配置")
    config_df = pd.DataFrame({
        '参数': ['向量化方法', '分类器', '最大特征数', 'N-gram 范围'],
        '值': ['TF-IDF', 'Logistic Regression', '10000', '(1, 2)']
    })
    st.dataframe(config_df)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("开始训练")
        st.warning("⚠️ 模型训练可能需要几秒钟，请耐心等待")
        
        if st.button("🚀 开始训练模型", type="primary"):
            with st.spinner("正在训练模型..."):
                result = train_sa_model()
                
                if result['success']:
                    st.success("✅ 模型训练完成！")
                    st.write(f"- 总样本数: {result['sample_count']}")
                    st.write(f"- 训练样本数: {result['train_samples']}")
                    st.write(f"- 测试样本数: {result['test_samples']}")
                    st.write(f"- 测试集准确率: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
                    st.write(f"- 模型保存位置: {result['model_path']}")
                    st.write(f"- Vectorizer 保存位置: {result['vectorizer_path']}")
                    
                    st.session_state.model_trained = True
                    st.balloons()
                else:
                    st.error(f"❌ 训练失败: {result['error']}")
                    if 'traceback' in result:
                        with st.expander("查看详细错误信息"):
                            st.code(result['traceback'])
    
    with col2:
        st.subheader("模型说明")
        st.markdown("""
        **使用的模型: TF-IDF + Logistic Regression**
        
        这是一个基于传统机器学习的情感分类方案，特点包括：
        - 训练速度快，无需 GPU
        - 解释性强，效果稳定
        - 适合中文短文本情感分类
        
        **技术方案:**
        - TF-IDF 向量化文本
        - Logistic Regression 分类器
        - 自动划分训练集和测试集
        - 输出准确率和分类报告
        """)

def show_real_time_analysis(sa_model):
    st.header("⚡ 实时分析")
    
    st.markdown("""
    上传新的评论数据，系统将自动进行分析，包括：
    - 📊 评论数量统计
    - ❤️ 情感倾向分布
    - 📋 主题关键词提取
    - ⚠️ 主要负面问题识别
    """)
    
    uploaded_file = st.file_uploader("上传新的评论数据 (CSV格式)", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✓ 成功加载 {len(df)} 条数据")
            
            st.markdown("### 数据预览")
            st.dataframe(df.head())
            
            st.markdown("---")
            st.subheader("字段映射")
            
            columns = df.columns.tolist()
            
            likely_text_columns = [col for col in columns if any(
                kw in col.lower() for kw in ['content', 'text', '评论', '内容', 'comment', 'review']
            )]
            
            if likely_text_columns:
                default_col = likely_text_columns[0]
            else:
                default_col = columns[0] if columns else None
            
            text_col = st.selectbox(
                "请选择包含评论内容的列",
                columns,
                index=columns.index(default_col) if default_col in columns else 0
            )
            
            df['cleaned_text'] = df[text_col].apply(clean_text)
            df['text_length'] = df['cleaned_text'].apply(get_text_length)
            
            st.markdown("---")
            
            if sa_model is None:
                st.error("❌ 情感分析模型未加载，请先在「模型训练」页面训练模型")
                return
            
            if st.button("🔍 开始实时分析", type="primary"):
                with st.spinner("正在进行分析..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("1/4: 进行情感分析...")
                    texts = df['cleaned_text'].tolist()
                    predictions = predict_sentiment(sa_model, texts)
                    
                    if predictions is not None:
                        df['sentiment_score'] = [p[1] for p in predictions]
                        
                        def categorize_sentiment(score):
                            if score >= 0.6:
                                return '正面'
                            elif score <= 0.4:
                                return '负面'
                            else:
                                return '中性'
                        
                        df['sentiment_category'] = df['sentiment_score'].apply(categorize_sentiment)
                    
                    progress_bar.progress(25)
                    
                    status_text.text("2/4: 进行主题分析...")
                    df['topics'] = df['cleaned_text'].apply(
                        lambda x: find_topics_by_keywords(x, topic_words_list)
                    )
                    
                    all_topics = []
                    for topics in df['topics']:
                        all_topics.extend(topics)
                    topic_counter = Counter(all_topics)
                    
                    progress_bar.progress(50)
                    
                    status_text.text("3/4: 生成分析报告...")
                    
                    sentiment_counts = df['sentiment_category'].value_counts()
                    
                    progress_bar.progress(75)
                    
                    status_text.text("4/4: 完成分析！")
                    progress_bar.progress(100)
                    
                    st.success("✅ 分析完成！")
                    
                    st.markdown("---")
                    st.header("📊 分析结果")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("总评论数", f"{len(df)}")
                    with col2:
                        positive = sentiment_counts.get('正面', 0)
                        st.metric("正面评论", f"{positive}", f"{positive/len(df)*100:.1f}%")
                    with col3:
                        neutral = sentiment_counts.get('中性', 0)
                        st.metric("中性评论", f"{neutral}", f"{neutral/len(df)*100:.1f}%")
                    with col4:
                        negative = sentiment_counts.get('负面', 0)
                        st.metric("负面评论", f"{negative}", f"{negative/len(df)*100:.1f}%")
                    
                    st.markdown("---")
                    
                    tab1, tab2, tab3, tab4 = st.tabs([
                        "❤️ 情感分析", 
                        "📋 主题分析", 
                        "⚠️ 负面问题", 
                        "💬 评论详情"
                    ])
                    
                    with tab1:
                        col_fig1, col_fig2 = st.columns(2)
                        
                        with col_fig1:
                            st.subheader("情感分布饼图")
                            fig, ax = plt.subplots(figsize=(8, 6))
                            colors = ['#2ecc71', '#3498db', '#e74c3c']
                            sentiment_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax, colors=colors, startangle=90)
                            ax.set_ylabel('')
                            st.pyplot(fig)
                        
                        with col_fig2:
                            st.subheader("情感分数分布")
                            fig, ax = plt.subplots(figsize=(8, 6))
                            df['sentiment_score'].hist(bins=50, ax=ax, color='purple', alpha=0.7, edgecolor='black')
                            ax.axvline(x=0.4, color='red', linestyle='--', label='负面阈值')
                            ax.axvline(x=0.6, color='green', linestyle='--', label='正面阈值')
                            ax.set_xlabel('情感分数')
                            ax.set_ylabel('评论数量')
                            ax.legend()
                            st.pyplot(fig)
                        
                        avg_score = df['sentiment_score'].mean()
                        st.metric("平均情感分数", f"{avg_score:.3f}", 
                                  delta=f"{'偏正面' if avg_score > 0.55 else '偏负面' if avg_score < 0.45 else '中性'}")
                    
                    with tab2:
                        st.subheader("主题分布")
                        
                        if topic_counter:
                            col_t1, col_t2 = st.columns(2)
                            
                            with col_t1:
                                fig, ax = plt.subplots(figsize=(10, 6))
                                topics_list = list(topic_counter.keys())
                                counts = list(topic_counter.values())
                                y_pos = np.arange(len(topics_list))
                                ax.barh(y_pos, counts, color='skyblue', edgecolor='black')
                                ax.set_yticks(y_pos)
                                ax.set_yticklabels(topics_list)
                                ax.invert_yaxis()
                                ax.set_xlabel('评论数量')
                                ax.set_title('各主题评论数量')
                                st.pyplot(fig)
                            
                            with col_t2:
                                fig, ax = plt.subplots(figsize=(10, 6))
                                colors = plt.cm.Set3(np.linspace(0, 1, len(topics_list)))
                                ax.pie(counts, labels=topics_list, autopct='%1.1f%%', colors=colors, startangle=90)
                                ax.set_title('主题分布饼图')
                                st.pyplot(fig)
                            
                            st.subheader("主题关键词")
                            for topic, keywords in topic_words_list.items():
                                count = topic_counter.get(topic, 0)
                                if count > 0:
                                    st.write(f"- **{topic}** ({count}条): {', '.join(keywords)}")
                        else:
                            st.info("未识别到明确的主题")
                    
                    with tab3:
                        st.subheader("⚠️ 主要负面问题分析")
                        
                        negative_mask = df['sentiment_category'] == '负面'
                        negative_df = df[negative_mask]
                        
                        if len(negative_df) > 0:
                            neg_topics = []
                            for topics in negative_df['topics']:
                                neg_topics.extend(topics)
                            neg_topic_counter = Counter(neg_topics)
                            
                            if neg_topic_counter:
                                st.write(f"**负面评论共 {len(negative_df)} 条，涉及的主要问题:**")
                                
                                neg_topic_df = pd.DataFrame({
                                    '问题主题': list(neg_topic_counter.keys()),
                                    '负面评论数': list(neg_topic_counter.values()),
                                    '占负面评论比例': [f"{v/len(negative_df)*100:.1f}%" for v in neg_topic_counter.values()]
                                }).sort_values('负面评论数', ascending=False)
                                
                                st.dataframe(neg_topic_df)
                                
                                fig, ax = plt.subplots(figsize=(10, 6))
                                top_neg_topics = list(neg_topic_counter.keys())[:10]
                                top_neg_counts = list(neg_topic_counter.values())[:10]
                                y_pos = np.arange(len(top_neg_topics))
                                ax.barh(y_pos, top_neg_counts, color='#e74c3c', edgecolor='black', alpha=0.8)
                                ax.set_yticks(y_pos)
                                ax.set_yticklabels(top_neg_topics)
                                ax.invert_yaxis()
                                ax.set_xlabel('负面评论数量')
                                ax.set_title('主要负面问题分布')
                                st.pyplot(fig)
                                
                                st.markdown("---")
                                st.subheader("💬 负面评论样例")
                                
                                sample_neg = negative_df.head(10)
                                for idx, row in enumerate(sample_neg.iterrows(), 1):
                                    i, data = row
                                    text = str(data['cleaned_text'])[:300]
                                    score = data['sentiment_score']
                                    topics = ', '.join(data['topics']) if data['topics'] else '无明确主题'
                                    
                                    st.markdown(f"""
                                    **{idx}. 情感分数: {score:.3f} | 涉及主题: {topics}**
                                    > {text}
                                    """)
                            else:
                                st.info("负面评论中未识别到明确的主题")
                        else:
                            st.success("✅ 没有负面评论！")
                    
                    with tab4:
                        st.subheader("💬 所有评论详情")
                        
                        display_df = df[[text_col, 'sentiment_score', 'sentiment_category', 'topics', 'text_length']].copy()
                        display_df.columns = ['评论内容', '情感分数', '情感类别', '涉及主题', '评论长度']
                        
                        sentiment_filter = st.multiselect(
                            "筛选情感类别",
                            ['正面', '中性', '负面'],
                            default=['正面', '中性', '负面']
                        )
                        
                        if sentiment_filter:
                            display_df = display_df[display_df['情感类别'].isin(sentiment_filter)]
                        
                        st.dataframe(display_df, use_container_width=True)
                        
                        csv = display_df.to_csv(index=False).encode('utf-8-sig')
                        st.download_button(
                            label="📥 下载分析结果",
                            data=csv,
                            file_name=f"分析结果_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime='text/csv'
                        )
        
        except Exception as e:
            st.error(f"处理文件时出错: {str(e)}")
            st.exception(e)

if __name__ == "__main__":
    main()
