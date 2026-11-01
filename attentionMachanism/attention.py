import math
import torch
import torch.nn as nn
from abc import ABC , abstractmethod

class attentionMachnism(nn.Module , ABC):
    pass

class selfAttention(attentionMachnism):
    pass

class crossAttention(attentionMachnism):
    pass

