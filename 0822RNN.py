#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install scikit-learn')


# In[2]:


get_ipython().system('pip install torch')


# In[2]:


import os, warnings
warnings.filterwarnings('ignore')
import numpy as np      # 수치 계산
import pandas as pd     # 표 형태 데이터 처리





from gensim.models.fasttext import load_facebook_model  
# 사전 학습된 FastText 임베딩 불러오기

from sklearn.model_selection import train_test_split  
# 데이터셋을 학습용/검증용/테스트용으로 나눔

import torch            # 인공지능 모델 학습 (PyTorch)
import torch.nn as nn   # 신경망 계층 구성
import torch.optim as optim  # 최적화 알고리즘 (SGD, Adam 등)

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score  
# 성능 평가 지표
from torch.optim.lr_scheduler import ReduceLROnPlateau  
# 학습률 자동 조정

from torch.nn.utils.rnn import pack_padded_sequence  
# 문장 길이가 다른 입력을 효율적으로 처리

from konlpy.tag import Okt  
# 한국어 형태소 분석기 (토큰화)

import torch.utils.data as data  
# 데이터셋을 미니배치 단위로 나누는 유틸


# In[44]:


CSV_PATH = "customer_trial_requests.csv"
FASTTEXT_BIN = "cc.ko.300.bin"
MAX_SEQ_LEN = 50
BATCH_SIZE = 16
EPOCHS = 100
SEED = 42
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
VAL_SIZE = 0.1
PATIENCE = 30


# In[5]:


np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# In[6]:


device


# In[7]:


df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
df


# In[8]:


df.dropna(subset=['Apply'], inplace=True)


# In[9]:


df.drop_duplicates(subset=['Apply'], keep='first', inplace=True)


# In[10]:


df.reset_index(drop=True, inplace=True)


# In[11]:


def score_to_label(score):
    return 0 if score < 3 else (1 if score == 3 else 2)
df['label'] = df['Score'].apply(score_to_label)


# In[12]:


y = df['label'].values


# In[13]:


from konlpy.tag import Okt
okt = Okt()
def tokenize_noun_adj(text):
    if not isinstance(text, str):
        return []
    pos = okt.pos(text, stem=True)
    return [word for word, tag in pos if tag in ['Noun', 'Adjective', 'Verb', 'Adverb']]


# In[14]:


df['tokens'] = df['Apply'].apply(tokenize_noun_adj)


# In[15]:


fasttext_model = load_facebook_model(FASTTEXT_BIN).wv
embedding_dim = fasttext_model.vector_size


# In[62]:


def build_vector_sequences(tokens_list, maxlen, kv):
    N = len(tokens_list)
    Xv = np.zeros((N, maxlen, kv.vector_size))
    length = np.zeros(N, int)
    for i, tokens in enumerate(tokens_list):
        tokens = tokens[-maxlen:]
        cnt = 0
        for j, w in enumerate(tokens):
            try:
                Xv[i,j] = kv.get_vector(w)
                cnt += 1
            except KeyError:
                continue
        length[i] = max(1, cnt)        
    return Xv, length            


# In[23]:


Xvec, lengAll = build_vector_sequences(df['tokens'], MAX_SEQ_LEN, fasttext_model)


# In[24]:


Xvec


# In[25]:


lengAll


# In[26]:


y = df['label'].values


# In[28]:


Xtr, Xte, ytr, yte, lentr, lente = train_test_split(Xvec, y, lengAll, test_size=0.2, random_state=SEED, stratify=y)


# In[29]:


X_tr, X_val, y_tr, y_val, len_tr, len_val = train_test_split(Xtr, ytr, lentr, test_size=VAL_SIZE, random_state=SEED, stratify=ytr)


# In[32]:


get_loader = lambda X, lens, y, shuffle: data.DataLoader(data.TensorDataset(torch.tensor(X).float(), torch.tensor(lens), torch.tensor(y)), BATCH_SIZE, shuffle)


# In[33]:


tr_loader = get_loader(X_tr, len_tr, y_tr, True)
val_loader = get_loader(X_val, len_val, y_val, False)
test_loader = get_loader(Xte, lente, yte, False)


# In[3]:


class SimpleRNNClassifier(nn.Module):
    # 클래스가 처음 만들어질 때 필요한 정보를 받아 초기화합니다.
    # 매개변수 설명:
    # - emb_dim: 단어 하나를 표현할 때 사용하는 숫자의 개수입니다. 예를 들어 300이면 단어 하나가 300개 숫자로 표현됩니다.
    # - hid_dim: RNN이 문장을 기억할 때 사용하는 숫자 벡터 크기입니다. 예를 들어 64면 64개의 숫자로 기억합니다.
    # - num_classes: 예측하려는 클래스의 개수입니다. 여기서는 3개입니다 (0, 1, 2).

    def __init__(self, emb_dim, hid_dim, num_classes):
        super().__init__()
        self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True)
        # nn.RNN 함수는 기본 형태의 RNN 모델을 만들어줍니다.
        # 매개변수:
        # - emb_dim: 단어 벡터의 길이입니다.
        # - hid_dim: RNN이 문장을 기억할 때 사용하는 숫자 벡터 길이입니다.
        # - batch_first=True: 데이터의 형태가 (문장 개수, 단어 개수, 단어 벡터 크기)임을 의미합니다.

        self.fc = nn.Sequential(
            nn.Dropout(0.5),                  # nn.Dropout은 과적합 방지를 위해 학습할 때 무작위로 일부 값을 빼는 기능입니다. 0.5는 50%를 의미합니다.
            nn.Linear(hid_dim, num_classes)   # nn.Linear는 문장의 마지막 정보를 사용하여 최종적으로 홍보 활동 여부를 예측합니다.
        )

    # forward는 실제로 데이터를 받아서 예측을 진행하는 함수입니다.
    # 매개변수:
    # - x: 입력되는 문장 데이터로, (문장 개수, 단어 개수, 단어 벡터 크기) 형태의 배열입니다.
    #   (예시는 "제품이 좋습니다"라는 리뷰가 있다면, ["제품", "좋다"]처럼 벡터로 변환되어 모델에 입력됩니다.)
    # - lens: 각 문장에 들어 있는 실제 단어의 개수입니다. 여기서는 직접 사용하지는 않습니다. (형식만 맞추기 위해 있습니다.)

    def forward(self, x, lens):
        _, h = self.rnn(x)   # RNN 모델로 문장을 읽고 마지막 기억 상태(h)를 반환합니다.
        return self.fc(h[-1])  # 마지막 단어를 읽었을 때 기억 상태를 이용해 홍보 활동 여부를 예측하여 반환합니다.


# In[36]:


rnn_model = SimpleRNNClassifier(embedding_dim, 64, 3)
rnn_model


# In[38]:


rnn_model = rnn_model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(rnn_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.9, min_lr=1e-6)
best_loss = float('inf')
patience_cnt = 0
best_state = None


# In[45]:


# range(EPOCHS)는 0부터 EPOCHS-1까지 반복합니다. 예: EPOCHS=100이면 0부터 99까지 100회 반복합니다.
for epoch in range(EPOCHS):

    # 모델을 학습 모드로 바꿔줌 (드롭아웃 같은 기능 활성화)
    rnn_model.train()

    # 이번 epoch 손실 합산 저장 변수
    loss_total = 0

    # 학습 데이터 배치 반복
    for xb, lb, yb in tr_loader:

        # 이전 단계의 gradient 초기화
        optimizer.zero_grad()

        # 모델에 데이터 입력 후 예측값 산출
        logits = rnn_model(xb.to(device), lb.to(device))

        # 손실 계산
        loss = criterion(logits, yb.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(rnn_model.parameters(), CLIP_NORM)
        optimizer.step()
        loss_total += loss.item()
    val_loss = 0
    rnn_model.eval()
    with torch.no_grad():
        for xb, lb, yb in val_loader:
            logi = rnn_model(xb.to(device), lb.to(device))
            val_loss += criterion(logi, yb.to(device)).item()
    val_loss /= len(val_loader)
    scheduler.step(val_loss)
    print(f'epoch: {epoch+1} Train:{loss_total/len(tr_loader):.4f} Val:{val_loss:.4f}')
    if val_loss < best_loss:
        best_loss = val_loss
        patience_cnt = 0
        best_state = rnn_model.state_dict()
    else:
        patience_cnt += 1
    if patience_cnt >= PATIENCE:
        print(f'Early Stopping')
        break


# In[46]:


rnn_model.load_state_dict(best_state)


# In[48]:


rnn_model.eval()
y_pred = []
with torch.no_grad():
    # 테스트 데이터를 한 번에 미니배치(16개씩)로 나누어서 사용합니다.
    # 각 xb는 입력 문장들의 벡터 데이터를 나타냅니다.
    # lb는 각 문장의 실제 길이지만, 이 모델에서는 사용되지 않고 형식만 맞춥니다.
    for xb, lb, _ in test_loader:
        # simple_rnn_model(xb.to(device), lb.to(device)): 모델에 데이터를 넣고 예측합니다.
        # xb는 입력 데이터로, 예를 들어 [['가격 좋다'], ['제품 별로']]와 같은 문장을 벡터로 변환한 데이터입니다.
        logits = rnn_model(xb.to(device), lb.to(device))

        # logits.argmax(1): 모델의 예측값 중에서 가장 가능성이 높은 클래스(라벨)을 선택합니다.
        # 예를 들어 [0.1, 0.2, 0.7]이면 가장 높은 값(0.7)을 가진 2번 클래스를 선택합니다.
        y_pred.extend(logits.argmax(1).cpu().numpy())


# In[49]:


print('정확도', accuracy_score(yte, y_pred))


# In[50]:


print('혼동행렬', confusion_matrix(yte, y_pred))


# In[51]:


print(classification_report(yte, y_pred, target_names=['홍보안함','보통','적극적임']))


# In[63]:


okt_tok = lambda text: [w for w, t in okt.pos(str(text), stem=True) if t in ['Noun', 'Adjective', 'Verb', 'Adverb']]


# In[86]:


def predict_sentence(model, sentence, tokenizer, kv, maxlen, device):
    # 실제 입력 문장 예시: "이 제품이 정말 좋아요!"
    # tokenizer를 사용하여 단어 단위로 나눕니다.
    # 예: ["제품", "정말", "좋다"]
    tokens = tokenizer(sentence)
    print(tokens)

    # 나눈 단어 목록(tokens)을 vectorize 함수로 숫자 벡터로 바꿉니다.
    # vectorize 함수는 각 단어를 FastText를 이용해 300개 숫자 벡터로 바꿉니다.
    # 예: [["제품", "정말", "좋다"] -> [[0.11, -0.23, ..., (300개 숫자)], [0.05, 0.32, ..., (300개 숫자)], [0.78, -0.12, ..., (300개 숫자)], [0, 0, 0, ...]]
    # 만약 maxlen=4인데 단어가 3개이면, 마지막은 숫자 0으로 채워집니다.
    X, lengths = build_vector_sequences(tokens, maxlen, kv)

    # 이렇게 변환된 숫자 벡터(X)를 파이토치 tensor 형태로 변환하여,
    # 모델이 데이터를 이해할 수 있도록 준비합니다.
    # 실제 예시: tensor 형태로 변환된 문장은 [[0.11, -0.23, ...]]의 모양으로 표현됩니다.
    X_tensor = torch.tensor(X).float().to(device)

    # 실제 단어 개수(lengths) 정보도 tensor 형태로 변환하여 전달합니다.
    # 실제 예시: lengths가 [3][0]이면, 문장에 단어가 3개라는 의미입니다.
    lengths_tensor = torch.tensor(lengths).to(device)

    # 이제 모델을 사용해 입력된 문장이 어떤 종류인지 예측합니다.
    model.eval()  # 모델을 평가 모드로 설정합니다.
    with torch.no_grad():  # 평가에서는 계산을 위한 별도의 학습이 없습니다. (메모리 절약 목적)
        logits = model(X_tensor, lengths_tensor)
        # logits에는 모델이 계산한 결과 숫자가 들어있습니다.
        # 예시: logits가 [1.2, 2.5, 0.7]이면, 두 번째 값(2.5)이 가장 높으므로 인덱스 1을 선택합니다.
        col_sums = logits.sum(dim=0)
        print(logits)
        print(col_sums)
        predicted_label = col_sums.argmax().item()

    # 모델이 반환한 숫자(predicted_label)는 다음과 같은 의미를 가집니다.
    # 0: 홍보 활동 안함
    # 1: 홍보 활동 보통
    # 2: 홍보 활동 열심히 함
    labels_meaning = {0: "홍보 활동 안함 (0)", 1: "홍보 활동 보통 (1)", 2: "홍보 활동 열심히 함 (2)"}

    # 실제 예측한 결과 라벨을 사람이 이해할 수 있는 형태로 반환합니다.
    # 예시: predicted_label이 1이면 "홍보 활동 보통 (1)" 반환
    return labels_meaning[predicted_label]


# In[87]:


while True:
    inp = input('\n입력하세요(종료:exit):')
    if inp.lower() == 'exit':
        break
    pred = predict_sentence(rnn_model, inp, okt_tok, fasttext_model, MAX_SEQ_LEN, device) 
    print(pred)


# In[73]:


for x, l, _ in tr_loader:
    print(x)
    print(l)
    break


# In[ ]:


안녕하세요 은평구에 살고 있는 25살 대학생입니다. 평소에 속이 좋지 않아 장거리여행을 화장실걱정으로 못하는 일이 많습니다. 귀사의 유산균을 먹고 테스트 해보고 싶습니다. 귀사의 무한한 성장을 기원하며 이만 글을 줄이겠습니다. 감사합니다.

