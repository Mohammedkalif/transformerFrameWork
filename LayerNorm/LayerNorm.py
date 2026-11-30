import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.parameter(torch.ones(ndim))
        self.bias = nn.parameter(torch.zeros(ndim)) if bias else None

    def forward(self , input):
        return F.layer_norm(input , self.weight.shape , self.weight , self.bias , 1e-5)
