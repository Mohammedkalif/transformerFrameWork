import torch
import torch.nn as nn
class MLP(nn.Module):
    def __init__(self, dModel , activeFunct=nn.GELU , bias = True , dropout = 0.1):
        super().__init__()
        self.inLayer = nn.Linear(dModel , 4*dModel , bias=bias)
        self.active = activeFunct()
        self.outLayer = nn.Linear(4*dModel , dModel , bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self , x):
        x = self.inLayer(x)
        x = self.active(x)
        x = self.outLayer(x)
        x = self.dropout(x)
        return x

# mlp = MLP(dModle=512 , activeFunc=nn.ReLU)
# sampleIP = torch.randn(2,10,512)
# sampleOP = mlp(sampleIP)
# print(sampleOP.shape)mlp = MLP(dModle=512 , activeFunc=nn.ReLU)
# sampleIP = torch.randn(2,10,512)
# sampleOP = mlp(sampleIP)
# print(sampleOP.shape)