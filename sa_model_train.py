# -*- coding: utf-8 -*-
import pandas as pd
import os
from setting import *

def model_train():
    try:
        from litNlp.train import SA_Model_Train
        
        if os.path.exists(sa_model_path_m) and os.path.exists(tokenize_path):
            print('预训练模型已存在，跳过训练')
            return
        
        train_data = pd.read_csv('data/label_comment.csv')
        train_data['text_cut'] = train_data['text'].apply(lambda x: " ".join(list(x)))
        label = train_data['label']
        train_data = train_data['text_cut']
        model = SA_Model_Train(max_words, embedding_dim, maxlen, tokenize_path, sa_model_path_m, train_method)
        model.train(train_data, label, num_classes=2, batch_size=256, epochs=2, verbose=1, evaluate=True)
        print('深度情感分析模型训练完毕')
    except ImportError:
        print('警告: litNlp 不可用，将使用基于规则的简单情感分析')
        print('跳过深度学习模型训练')
    except Exception as e:
        print(f'模型训练时出错: {e}')
        print('将使用基于规则的简单情感分析')

# if __name__ == '__main__':
#     # run model trian
#     model_train()