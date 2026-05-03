# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from setting import *
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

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

def topic_sa_analysis():
    sa_model = get_sentiment_model()
    if not os.path.exists(topic_emotion_pic):
        os.mkdir(topic_emotion_pic)
        print(topic_emotion_pic+'文件夹已经建立，请查看当前文件路径')
    for key_word in topic_words_list.keys():
        sa_analysis_(key_word, sa_model)

def sa_analysis_(key_word, sa_model):
    print('{} 正在执行...'.format(key_word))
    try:
        key_txt = open('{}/{}.txt'.format(topic_path, key_word), 'r', encoding='utf-8').readlines()
        if not key_txt:
            print('{} 没有找到相关评论，跳过'.format(key_word))
            return
        sentiments_score_predict = sa_model.predict(key_txt)
        sentiments_score_list = [i[1] for i in sentiments_score_predict]
        plt.hist(sentiments_score_list, bins=np.arange(0, 1, 0.01))
        plt.xlabel("情感值")
        plt.ylabel("评论数目")
        plt.title(key_word+'-情感极性分布图')
        plt.savefig('{}/{}.png'.format(topic_emotion_pic, key_word))
        plt.close()
        print('{} 情感极性图完成'.format(key_word))
    except FileNotFoundError:
        print('{} 文件不存在，跳过'.format(key_word))

# if __name__ == '__main__':
#     # 添加多线程提升预测速度
#     topic_sa_analysis()
