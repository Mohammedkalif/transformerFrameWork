import math
import torch
import torch.nn as nn
from abc import ABC , abstractmethod

class attentionMachanism(nn.Module):
    def __init__(self, dModel, nHeads, dropout=0.1):
        super().__init__()
        assert dModel % nHeads == 0
        self.dModel = dModel
        self.nHeads = nHeads
        self.headDim = dModel // nHeads

        self.wq = nn.Linear(dModel, dModel)
        self.wk = nn.Linear(dModel, dModel)
        self.wv = nn.Linear(dModel, dModel)
        self.wo = nn.Linear(dModel, dModel)
        self.dropOut = nn.Dropout(dropout)

    def forward(self, query, key = None, value = None, mask=None):
        key = query if key is None else key
        value = query if value is None else value
        batchSize = query.size(0)
        q = self.wq(query).view(batchSize, -1, self.nHeads, self.headDim).transpose(1, 2)
        k = self.wk(key).view(batchSize, -1, self.nHeads, self.headDim).transpose(1, 2)
        v = self.wv(value).view(batchSize, -1, self.nHeads, self.headDim).transpose(1, 2)
        score = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.headDim)
        
        if mask is not None:
            score = score.masked_fill(mask, float('-inf'))

        weight = torch.softmax(score, dim=-1)
        weight = self.dropOut(weight)

        outPut = torch.matmul(weight, v)
        outPut = outPut.transpose(1, 2).contiguous().view(batchSize, -1, self.dModel)
        
        return self.wo(outPut)

class CasualSelfAttention(attentionMachanism):
    def forward(self, query, key=None, value=None, mask=None):
        seqLen = query.size(1)
        casualMask = torch.triu(torch.ones(seqLen , seqLen , device=query.device , dtype=torch.bool) , diagonal=1)

        if mask is not None:
            casualMask = casualMask | mask

        return super().forward(query, key, value, mask = casualMask)