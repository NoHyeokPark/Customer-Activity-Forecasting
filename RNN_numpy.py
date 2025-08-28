#!/usr/bin/env python
# coding: utf-8

# In[2]:


import math
import numpy as np


# In[3]:


def tanh(x):
    return math.tanh(x)


# In[4]:


def softmax(x):
    exp_x = np.exp(x)
    exp_sum = np.sum(exp_x)
    return (exp_x / exp_sum)


# In[6]:


h = [1,0,0,0]
e = [0,1,0,0]
l = [0,0,1,0]
o = [0,0,0,1]


# In[8]:


inputs = np.array([h,e,l,l], dtype=np.float32)


# In[19]:


Wxh = np.array([0.5, -0.3, 0.8, -0.2], dtype=np.float32)
b = 0.0
Whh = 0.4
Why = np.array([0.6, -0.3, 0.2, 0.8], dtype=np.float32)
h_t = 0.0


# In[16]:


for step, x in enumerate(inputs[0:1]):
    print('='*100)
    print(f'단계 {step+1}')
    print(f'입력 x={x}')
    Wxh_x = np.dot(x, Wxh)
    print(f'입력 Wxh: {Wxh_x}')
    h = h_t * Whh
    print(f'은닉 {h}')
    h_t = tanh(Wxh_x + h)
    print(f'새 은닉 h_t : {h_t:.4f}\n')


# In[17]:


for step, x in enumerate(inputs[1:2]):
    print('='*100)
    print(f'단계 {step+1}')
    print(f'입력 x={x}')
    Wxh_x = np.dot(x, Wxh)+b
    print(f'입력 Wxh: {Wxh_x}')
    h = h_t * Whh
    print(f'은닉 h_t * Whh: {h}')
    h_t = tanh(Wxh_x + h)
    print(f'새 은닉 h_t : {h_t:.4f}\n')


# In[20]:


for step, x in enumerate(inputs):
    print('='*100)
    print(f'단계 {step+1}')
    print(f'입력 x={x}')
    Wxh_x = np.dot(x, Wxh)
    print(f'입력 Wxh: {Wxh_x}')
    h = h_t * Whh
    print(f'은닉 h_t * Whh: {h}')
    h_t = tanh(Wxh_x + h)
    print(f'새 은닉 h_t : {h_t:.4f}\n')


# In[22]:


y_raw = np.dot(Why, h_t)
print(y_raw)
y_pred = softmax(y_raw)
print(y_pred)


# In[ ]:




