#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
df = pd.read_csv("customer_trial_requests.csv")
df.dropna(subset=['Apply'], inplace=True)


# In[2]:


def score_to_label(score):
    return 0 if score < 3 else (1 if score == 3 else 2)
df['label'] = df['Score'].apply(score_to_label)


# In[4]:


get_ipython().system('pip install konlpy')


# In[12]:


from konlpy.tag import Okt
okt = Okt()
def tokenize_noun_adj(text):
    if not isinstance(text, str):
        return []
    pos = okt.pos(text, stem=True)
    return [word for word, tag in pos if tag in ['Noun', 'Adjective', 'Verb', 'Adverb']]


# In[6]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
model = BiRNNOnVec(embedding_dim=300, hidden1=64, hidden2=32, num_classes=3)


# In[13]:


get_ipython().system('pip install wordcloud')


# In[7]:


import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os


# In[6]:


plt.style.use('ggplot')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False


# In[16]:


df


# In[7]:


df.isnull().sum()


# In[8]:


df.reset_index(drop=True, inplace=True)


# In[20]:


df


# In[9]:


text = ' '.join(df['Apply'])


# In[24]:


wc1 = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc1.generate(text)
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('review keyword', fontsize=16)
plt.show()


# In[25]:


wc1 = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc1.generate(' '.join(tokenize_noun_adj(text)))
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('review keyword 주,목', fontsize=16)
plt.show()


# In[26]:


wc1 = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc1.generate(' '.join(tokenize_noun_adj(' '.join(df.loc[df['label'] == 2, 'Apply']))))
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('review keyword label2', fontsize=16)
plt.show()


# In[27]:


wc1 = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc1.generate(' '.join(tokenize_noun_adj(' '.join(df.loc[df['label'] == 0, 'Apply']))))
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('review keyword label0', fontsize=16)
plt.show()


# In[14]:


from collections import Counter

tokens_label2 = tokenize_noun_adj(' '.join(df.loc[df['label'] == 2, 'Apply']))
tokens_label0 = tokenize_noun_adj(' '.join(df.loc[df['label'] == 0, 'Apply']))

# 각 라벨의 단어 빈도
freq2 = Counter(tokens_label2)
freq0 = Counter(tokens_label0)

# 차이 계산 (0보다 큰 경우만 반영)
diff_freq = {word: freq2[word] - freq0.get(word, 0) for word in freq2 if freq2[word] - freq0.get(word, 0) > 0}
wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc.generate_from_frequencies(diff_freq)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label2 vs Label0 Difference 빈도 Keywords', fontsize=16)
plt.show()


# In[29]:


tokens_label2 = tokenize_noun_adj(' '.join(df.loc[df['label'] == 2, 'Apply']))
tokens_label0 = tokenize_noun_adj(' '.join(df.loc[df['label'] == 0, 'Apply']))

# 차이 구하기 (label2에만 있는 단어 위주)
diff_tokens = [t for t in tokens_label2 if t not in tokens_label0]

# 워드클라우드 생성
wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc.generate(' '.join(diff_tokens))

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label2 - Label0 Difference Keywords', fontsize=16)
plt.show()


# In[30]:


diff_tokens = [t for t in tokens_label0 if t not in tokens_label2]

# 워드클라우드 생성
wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc.generate(' '.join(diff_tokens))

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label0 - Label2 Unic Keywords', fontsize=16)
plt.show()


# In[31]:


diff_freq = {word: freq0[word] - freq2.get(word, 0) for word in freq0 if freq0[word] - freq2.get(word, 0) > 0}

wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc.generate_from_frequencies(diff_freq)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label0 vs Label2 Difference Keywords', fontsize=16)
plt.show()


# In[20]:


tokens_label2 = tokenize_noun_adj(' '.join(str(c) for c in df.loc[df['label'] == 2, 'Addr']))
tokens_label0 = tokenize_noun_adj(' '.join(str(c) for c in df['Addr']))

# 각 라벨의 단어 빈도
freq2 = Counter(tokens_label2)
freq0 = Counter(tokens_label0)

# 차이 계산 (0보다 큰 경우만 반영)
diff_freq = {word: freq2[word] / freq0.get(word, 0) for word in freq2 if freq2[word] / freq0.get(word, 0) > 0}
wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', width=800, height=400, background_color='white')
wordcloud = wc.generate_from_frequencies(diff_freq)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label2 / total Addr Keywords', fontsize=16)
plt.show()


# In[12]:


df['Addr'].value_counts()


# In[29]:


# 1. 텍스트 결합 & 전처리
text2 = df.loc[df['label'] == 2, 'SNS'].dropna().astype(str)
text_total = df['SNS'].dropna().astype(str)

# 2. 명사/형용사 토큰화
tokens_label2 = text2
tokens_total = text_total

# 3. 단어 빈도 계산
freq2 = Counter(tokens_label2)
freq_total = Counter(tokens_total)

# 4. 라벨2 / 전체 비율 계산
# 전체에 없는 단어는 제외 (0 나누기 방지)
ratio_freq = {word: freq2[word] / freq_total[word] 
              for word in freq2 if freq_total.get(word, 0) > 0}

# 5. 워드클라우드 생성
wc = WordCloud(
    font_path='C:/Windows/Fonts/malgun.ttf',
    width=800, height=400,
    background_color='white'
)

wordcloud = wc.generate_from_frequencies(ratio_freq)

# 6. 시각화
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Label2 / Total SNS Keywords', fontsize=16)
plt.show()


# In[30]:


get_ipython().system('pip install gensim')


# In[8]:


from gensim.models.fasttext import load_facebook_model
CSVpath = "customer_trial_requests.csv"
FASTTEXT_BIN = "cc.ko.300.bin"
MAX_SEQ_LEN = 50


# In[9]:


df.drop_duplicates(subset=['Apply'], keep='first', inplace=True)


# In[10]:


df.reset_index(drop=True, inplace=True)


# In[11]:


y = df['label'].values
y


# In[13]:


tokenize_noun_adj('안녕하세요 반가워요 또만나요')


# In[14]:


df['tokens'] = df['Apply'].apply(tokenize_noun_adj)


# In[15]:


df


# In[26]:


fasttext_model = load_facebook_model(FASTTEXT_BIN)
embedding_dim = fasttext_model.vector_size


# In[27]:


kv = fasttext_model.wv
kv["파이썬"]


# In[18]:


kv.most_similar('핸드폰', topn=3)


# In[23]:


kv.most_similar(positive=['과일', '빨강'], negative=['색'], topn=3)


# In[24]:


def build_vector_sequences(tokens_list, maxlen, kv, embedding_dim):
    N = len(tokens_list)
    Xv = np.zeros((N, maxlen, embedding_dim), dtype=np.float32)
    for i, tokens in enumerate(tokens_list):
        if len(tokens) > maxlen:
            tokens = tokens[-maxlen:]
        for j, w in enumerate(tokens):
            try:
                Xv[i,j,:] = kv.get_vector(w)
            except keyError:
                pass
    return Xv            


# In[31]:


x_vec = build_vector_sequences(df['tokens'].tolist(), MAX_SEQ_LEN, kv, embedding_dim)
x_vec


# In[29]:


import numpy as np


# In[ ]:




