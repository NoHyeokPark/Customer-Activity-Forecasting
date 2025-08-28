#!/usr/bin/env python
# coding: utf-8

# In[1]:


# 운영 체제와 경고 메시지 관련 설정입니다.
import os, warnings
warnings.filterwarnings("ignore")  # 코드 실행 중 불필요한 경고를 숨깁니다.

# 데이터 처리 및 인공지능 학습에 필요한 라이브러리를 불러옵니다.
import numpy as np  # 수치 계산을 위한 라이브러리입니다.
import pandas as pd  # 표 형태 데이터를 처리하는 라이브러리입니다.
import torch  # 인공지능 모델 학습을 위한 라이브러리입니다.
import torch.nn as nn  # 인공지능 모델의 계층을 구성하는 모듈입니다.
import torch.optim as optim  # 모델 학습 방법(최적화 방법)을 제공하는 모듈입니다.

# 데이터셋 분리 및 평가 지표 계산을 위한 라이브러리입니다.
from sklearn.model_selection import train_test_split  # 데이터를 훈련용과 평가용으로 나누는 함수입니다.
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score  # 성능 평가를 위한 지표입니다.

# 학습 효율을 높이기 위한 추가 라이브러리입니다.
from torch.optim.lr_scheduler import ReduceLROnPlateau  # 학습률을 자동으로 조정해주는 함수입니다.
from torch.nn.utils.rnn import pack_padded_sequence  # 문장 길이에 맞춰 효율적으로 처리하는 함수입니다.
from gensim.models.fasttext import load_facebook_model  # 단어를 숫자 벡터로 변환하는 모델입니다.
from konlpy.tag import Okt  # 한글 문장을 형태소로 나누는 도구입니다.
import torch.utils.data as data  # 데이터를 미니배치로 나눠주는 도구입니다.


# In[2]:


CSV_PATH = "customer_trial_requests.csv"
# CSV_PATH: 서술할 데이터가 저장된 csv 파일의 이름입니다.
# 여기서는 'customer_trial_requests.csv' 라는 파일을 사용합니다.

FASTTEXT_BIN = "cc.ko.300.bin"
# FASTTEXT_BIN: FastText라는 모델을 돌리는 데 사용할 파일의 이름입니다.
# FastText는 단어를 컴퓨터가 이해할 수 있도록 수치로 바꿔주는 모델입니다.
# 'cc.ko.300.bin' 파일은 미리 학습된 한글 단어 벡터를 담고 있습니다.

MAX_SEQ_LEN = 50
# MAX_SEQ_LEN: 한 문장에서 최대 몇 개의 단어까지 사용할지를 정하는 값입니다.
# 문장이 이보다 길면 앞부분을 자르고 뒤에서부터 50개의 단어만 사용합니다.
# 문장이 짧으면 남는 자리는 숫자 0으로 채워서 길이를 맞춥니다.

BATCH_SIZE = 16
# BATCH_SIZE: 한 번에 인공지능이 학습할 데이터의 개수입니다.
# 여기서는 16개의 데이터를 한 번에 묶어서 학습합니다.
# 이 값이 크면 한 번 학습에 사용하는 데이터가 많아져서 더 빠르게 학습되지만 메모리를 더 많이 사용합니다.
# 작으면 학습 속도가 조금 느려질 수 있지만 메모리를 적게 사용하고 더 세밀한 학습이 가능합니다.

EPOCHS = 100
# EPOCHS: 전체 데이터를 몇 번 반복해서 학습할지를 정하는 값입니다.
# 100으로 설정하면 전체 데이터를 100번 반복하여 학습합니다.
# 이 숫자가 너무 작으면 학습이 제대로 이뤄어지지 않고, 너무 크면 과도한 학습(과적합)이 될 수 있습니다.
# 불필요한 학습을 방지하여 시간을 절약하고 과도한 학습을 피하게 합니다.

SEED = 42
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
VAL_SIZE = 0.1
PATIENCE = 7


# In[3]:


np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device


# In[4]:


df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")


# In[5]:


df.dropna(subset=['Apply'], inplace=True)
df.drop_duplicates(subset=['Apply'], keep='first', inplace=True)
df.reset_index(drop=True, inplace=True)


# In[6]:


def score_to_label(score):
    return 0 if score < 3 else (1 if score == 3 else 2)
df['label'] = df['Score'].apply(score_to_label)
okt = Okt()
def tokenize_noun_adj(text):
    if not isinstance(text, str):
        return []
    pos = okt.pos(text, stem=True)
    return [word for word, tag in pos if tag in ['Noun', 'Adjective', 'Verb', 'Adverb']]


# In[7]:


df['tokens'] = df['Apply'].apply(tokenize_noun_adj)
fasttext_model = load_facebook_model(FASTTEXT_BIN).wv
embedding_dim = fasttext_model.vector_size


# In[8]:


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


# In[9]:


Xvec, lengAll = build_vector_sequences(df['tokens'], MAX_SEQ_LEN, fasttext_model)
y = df['label'].values
Xtr, Xte, ytr, yte, lentr, lente = train_test_split(Xvec, y, lengAll, test_size=0.2, random_state=SEED, stratify=y)
X_tr, X_val, y_tr, y_val, len_tr, len_val = train_test_split(Xtr, ytr, lentr, test_size=VAL_SIZE, random_state=SEED, stratify=ytr)
get_loader = lambda X, lens, y, shuffle: data.DataLoader(data.TensorDataset(torch.tensor(X).float(), torch.tensor(lens), torch.tensor(y)), BATCH_SIZE, shuffle)
tr_loader = get_loader(X_tr, len_tr, y_tr, True)
val_loader = get_loader(X_val, len_val, y_val, False)
test_loader = get_loader(Xte, lente, yte, False)


# In[10]:


class SimpleRNNClassifier(nn.Module):
    # 클래스가 처음 만들어질 때 필요한 정보를 받아 초기화합니다.
    # 매개변수 설명:
    # - emb_dim: 단어 하나를 표현할 때 사용하는 숫자의 개수입니다. 예를 들어 300이면 단어 하나가 300개 숫자로 표현됩니다.
    # - hid_dim: RNN이 문장을 기억할 때 사용하는 숫자 벡터 크기입니다. 예를 들어 64면 64개의 숫자로 기억합니다.
    # - num_classes: 예측하려는 클래스의 개수입니다. 여기서는 3개입니다 (0, 1, 2).

    def __init__(self, emb_dim, hid_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)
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
        _, (h, c) = self.lstm(x)   # RNN 모델로 문장을 읽고 마지막 기억 상태(h)를 반환합니다.
        return self.fc(h[-1])  # 마지막 단어를 읽었을 때 기억 상태를 이용해 홍보 활동 여부를 예측하여 반환합니다.


# In[11]:


lstm_model = SimpleRNNClassifier(embedding_dim, 64, 3)
lstm_model = lstm_model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(lstm_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.9, min_lr=1e-6)
best_loss = float('inf')
patience_cnt = 0
best_state = None


# In[12]:


'''
for epoch in range(EPOCHS):

    # 모델을 학습 모드로 바꿔줌 (드롭아웃 같은 기능 활성화)
    lstm_model.train()

    # 이번 epoch 손실 합산 저장 변수
    loss_total = 0

    # 학습 데이터 배치 반복
    for xb, lb, yb in tr_loader:

        # 이전 단계의 gradient 초기화
        optimizer.zero_grad()

        # 모델에 데이터 입력 후 예측값 산출
        logits = lstm_model(xb.to(device), lb.to(device))

        # 손실 계산
        loss = criterion(logits, yb.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(lstm_model.parameters(), CLIP_NORM)
        optimizer.step()
        loss_total += loss.item()
    val_loss = 0
    lstm_model.eval()
    with torch.no_grad():
        for xb, lb, yb in val_loader:
            logi = lstm_model(xb.to(device), lb.to(device))
            val_loss += criterion(logi, yb.to(device)).item()
    val_loss /= len(val_loader)
    scheduler.step(val_loss)
    print(f'epoch: {epoch+1} Train:{loss_total/len(tr_loader):.4f} Val:{val_loss:.4f}')
    if val_loss < best_loss:
        best_loss = val_loss
        patience_cnt = 0
        best_state = lstm_model.state_dict()
    else:
        patience_cnt += 1
    if patience_cnt >= PATIENCE:
        print(f'Early Stopping')
        break
'''


# In[13]:


patience_cnt = 0


# In[14]:


# range(EPOCHS)는 0부터 EPOCHS-1까지 반복합니다. 예: EPOCHS=100이면 0부터 99까지 100회 반복입니다.
for epoch in range(EPOCHS):

    # simple_lstm_model.train()은 모델을 학습 모드로 바꿉니다. 드롭아웃(dropout) 같은 학습 시만 사용하는 기능을 활성화 합니다.
    lstm_model.train()

    # loss_total은 이번 epoch의 전체 훈련 데이터에서 발생한 손실값을 저장하는 변수입니다.
    loss_total = 0

    # train_loader는 앞에서 만든 훈련 데이터의 묶음입니다.
    # 한 번에 16개씩 데이터를 꺼내 xb(문장 벡터), lb(문장 길이), yb(정답 라벨)에 저장합니다.
    for xb, lb, yb in tr_loader:

        # optimizer.zero_grad()는 이전 단계의 기울기(gradient)를 초기화하는 작업입니다.
        # 기울기는 각 가중치가 어떻게 조정되어야 할지 알려주는 값으로, 매번 초기화해야 합니다.
        optimizer.zero_grad()

        # logits는 모델이 데이터를 보고 예측한 결과입니다. (예측값)
        # 매개변수:
        # - xb.to(device): 입력 문장 벡터를 모델이 실행 중인 장치(GPU 또는 CPU)로 이동시킵니다.
        # - lb.to(device): 문장의 길이 데이터를 동일하게 이동시킵니다.
        logits = lstm_model(xb.to(device), lb.to(device))

        # 손실(Loss)을 계산합니다. 손실은 예측한 값과 실제 정답의 차이 정도를 숫자로 나타낸 것입니다.
        # 매개변수:
        # - logits: 모델이 예측한 값입니다.
        # - yb.to(device): 실제 정답 라벨입니다. 역시 GPU 또는 CPU로 이동시킵니다.
        loss = criterion(logits, yb.to(device))

        # loss.backward()는 기울기(gradient)를 계산합니다. 이 과정을 각 가중치가 어떻게 변경되어야 손실이 줄어드는지 알아냅니다.
        loss.backward()

        # clip_grad_norm_ 함수는 기울기의 크기를 제한하는 기능입니다.
        # 기울기가 너무 크면 가중치를 너무 많이 변경해 학습이 불안정해질 수 있으므로 제한해줍니다.
        # 매개변수:
        # - simple_lstm_model.parameters(): 기울기를 제한할 대상 가중치입니다.
        # - CLIP_NORM: 기울기의 최대 크기입니다. 이 값보다 크면 자동으로 줄여줍니다.
        nn.utils.clip_grad_norm_(lstm_model.parameters(), CLIP_NORM)

        # optimizer.step()은 계산된 기울기를 바탕으로 실제로 가중치를 조금씩 조정하여 손실을 줄여나갑니다.
        optimizer.step()

        # 이번 미니 배치의 손실값을 전체 손실값에 더합니다.
        loss_total += loss.item()
    # 이번 epoch의 검증 데이터를 이용해 모델 성능을 측정합니다.
    # val_loss는 검증 데이터에서 발생한 손실값을 저장하는 변수입니다.
    val_loss = 0

    # simple_lstm_model.eval()은 모델을 평가 모드로 바꿉니다. 평가 시에는 드롭아웃 등의 기능을 끕니다.
    lstm_model.eval()

    # torch.no_grad()는 평가 시 기울기를 계산하지 않고 메모리를 절약하도록 합니다.
    with torch.no_grad():

        # 검증 데이터를 한 번에 16개씩 불러와서 사용합니다.
        for xb, lb, yb in val_loader:

            # 검증 데이터의 예측값을 얻습니다.
            logits = lstm_model(xb.to(device), lb.to(device))

            # 검증 데이터의 손실을 계산하고 더합니다.
            val_loss += criterion(logits, yb.to(device)).item()

        # 현재 검증 손실이 지금까지의 최고(best_loss)보다 낮으면, 즉 성능이 개선되었으면,
        print(f'epoch: {epoch+1} Train:{loss_total/len(tr_loader):.4f} Val:{val_loss:.4f}')
        if val_loss < best_loss:
            best_loss = val_loss  # 최고 손실값을 업데이트합니다.
            patience_cnt = 0     # 성능 개선을 기다리는 횟수를 초기화합니다.
            best_state = lstm_model.state_dict()  # 현재 모델 상태를 저장합니다.
        else:
            patience_cnt += 1  # 성능이 개선되지 않았으므로 기다리는 횟수를 1 증가시킵니다.

        # patience_cnt가 미리 정한 PATIENCE(예:7)를 넘어가면, 더 이상 성능 개선이 어렵다고 판단하여 학습을 중단합니다.
        if patience_cnt >= PATIENCE:
            print(f"Early stopping!")
            break  # 반복문(for)을 멈추고 학습을 종료합니다.


# In[15]:


lstm_model.load_state_dict(best_state)


# In[16]:


lstm_model.eval()
y_pred = []
with torch.no_grad():
    # 테스트 데이터를 한 번에 미니배치(16개씩)로 나누어서 사용합니다.
    # 각 xb는 입력 문장들의 벡터 데이터를 나타냅니다.
    # lb는 각 문장의 실제 길이지만, 이 모델에서는 사용되지 않고 형식만 맞춥니다.
    for xb, lb, _ in test_loader:
        # simple_rnn_model(xb.to(device), lb.to(device)): 모델에 데이터를 넣고 예측합니다.
        # xb는 입력 데이터로, 예를 들어 [['가격 좋다'], ['제품 별로']]와 같은 문장을 벡터로 변환한 데이터입니다.
        logits = lstm_model(xb.to(device), lb.to(device))

        # logits.argmax(1): 모델의 예측값 중에서 가장 가능성이 높은 클래스(라벨)을 선택합니다.
        # 예를 들어 [0.1, 0.2, 0.7]이면 가장 높은 값(0.7)을 가진 2번 클래스를 선택합니다.
        y_pred.extend(logits.argmax(1).cpu().numpy())


# In[17]:


print('정확도', accuracy_score(yte, y_pred))
print('혼동행렬', confusion_matrix(yte, y_pred))


# In[18]:


print(classification_report(yte, y_pred, target_names=['홍보안함','보통','적극적임']))


# In[19]:


okt_tok = lambda text: [w for w, t in okt.pos(str(text), stem=True) if t in ['Noun', 'Adjective', 'Verb', 'Adverb']]
def predict_sentence(model, sentence, tokenizer, kv, maxlen, device):
    # 실제 입력 문장 예시: "이 제품이 좋을 좋아요"
    # tokenizer를 사용하여 단어로 나눠줄 나눠줍니다.
    # 예: ["제품", "좋을", "좋아"]
    tokens = tokenizer(sentence)

    # 나눈 단어 목록(tokens)을 vectorize 함수로 숫자 벡터로 바꿔줍니다.
    # vectorize 함수는 각 단어를 FastText를 이용해서 300개 숫자 벡터로 바꿔줍니다.
    # 예: ["제품", "좋을", "좋아"]
    # [[0.11, -0.23, ... (300개 숫자)], [0.79, -0.12, ... (300개 숫자)], [0, 0, 0, ...]]
    # 문장 maxlen보다 단어가 3개이면, 뒤쪽으로 숫자 0으로 채워줍니다.
    X, lengths = vectorize([tokens], maxlen, kv)

    # 이렇게 변환을 숫자 벡터(X)를 파이토치의 tensor 형태로 변환하여,
    # 모델이 데이터를 이해할 수 있도록 준비합니다.
    # 실제 예시: 모서 형태로 변환을 문장은 [[0.11, -0.23, ...]]의 모양으로 표현됩니다.
    X_tensor = torch.tensor(X).float().to(device)

    # 실제 단어 개수(lengths) 숫자로 문서 형태로 변환하여 모델입니다.
    # 실제 예시: lengths가 [3]이면, 문장의 단어가 3개는 의미입니다.
    lengths_tensor = torch.tensor(lengths).to(device)

    # 이제 모델을 사용하여 업무를 문장의 어떤 종류인지 예측합니다.
    model.eval()  # 모델을 평가 모드로 모드로 설정합니다.
    with torch.no_grad():  # 훈련에서는 계산을 위한 올드 메모리 절약됩니다. (메모리 절약 목적)
        logits = model(X_tensor, lengths_tensor)
        # logits은 모델이 계산을 교육 숫자 형태의 함이 됩니다.
        # 예시: logits가 [1.2, 1.5, 0.7]이면, 두 번째 클래스(2.5)이 가장 높으므로 인덱스 1로 선택합니다.
        predicted_label = logits.argmax(1).item()

    # 모델이 변호를 숫자(predicted_label)는 다음과 같은 의미를 가집니다.
    # 예시: predicted_label이 1이면 "좋은 경험 보통 (1)" 또는
    # - 0: 좋은 경험 안함 (0)°,    1: "좋은 경험 보통 (1)",    2: "좋은 경험 올라야 함 (2)"
    labels_meaning = {    0: "홍보 활동 안함 (0)",    1: "홍보 활동 보통 (1)",    2: "홍보 활동 많이 함 (2)"    }

    # 실제 예측을 숫자 라벨을 사용이 이해할 수 있는 형태로 변환합니다.
    # 예시: predicted_label이 1이면 "좋은 경험 보통 (1)" 반환
    return labels_meaning[predicted_label]


# In[20]:


def vectorize(tokens, maxlen, kv):
    # 전체 문장 개수와 각 단어의 벡터 길이를 사용하여 초기 배열을 만듭니다.
    X = np.zeros((len(tokens), maxlen, kv.vector_size))

    # 각 문장의 실제 단어 개수를 저장할 배열을 만듭니다.
    lengths = np.zeros(len(tokens), int)

    # 모든 문장을 하나씩 처리합니다.
    for i, toks in enumerate(tokens):
        # 문장의 길이가 maxlen보다 크면 앞부분을 자르고 마지막 부분을 남깁니다.
        toks = toks[-maxlen:]
        cnt = 0  # 각 문장에서 성공적으로 벡터로 바꾼 단어 개수를 세는 변수입니다.

        # 각 문장 안의 단어를 벡터로 바꿉니다.
        for j, w in enumerate(toks):
            try:
                # kv.get_vector(w): FastText 모델에서 해당 단어(w)의 숫자 벡터를 가져옵니다.
                X[i, j] = kv.get_vector(w)
                cnt += 1  # 성공하면 cnt를 1 증가시킵니다.
            except KeyError:
                # 단어가 FastText 모델에 없으면 넘어갑니다.
                continue

        # 각 문장의 실제 단어 개수를 기록합니다. 최소 1 이상의 값을 가지도록 합니다.
        lengths[i] = max(1, cnt)

    # 최종적으로 문장들을 숫자 벡터로 변환한 결과와 각 문장의 실제 길이를 반환합니다.
    return X, lengths


# In[21]:


while True:
    inp = input('\n입력하세요(종료:exit):')
    if inp.lower() == 'exit':
        break
    pred = predict_sentence(lstm_model, inp, okt_tok, fasttext_model, MAX_SEQ_LEN, device) 
    print(pred)


# In[ ]:




