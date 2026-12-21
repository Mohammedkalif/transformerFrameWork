import torch
from torch import Tensor , nn
from torch.nn import functional as F
from ...interfaces import Attention , AttentionOutput , KVCache
from ...registry import register_component
from ...utils.masks import causal_mask, normalize_mask


@register_component("attention" , "multihead")
class MultiHeadAttention(Attention):
    supports_cache = True
    def __init__(self, d_model : int , n_heads : int , dropout : float = 0.0 , context_dim : int | None = None , bias: bool = True):
        super().__init__()
        if n_heads < 0 or d_model % n_heads:
            raise ValueError("Multihead attemtion requriers d_model divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model , d_model , bias=bias)
        self.v_proj = nn.Linear(d_model , d_model , bias=bias)
        self.k_proj = nn.Linear(d_model , d_model , bias=bias)
        self.out_proj = nn.Linear(d_model , d_model , bias=bias)

    def _split(self , x:Tensor):
        return x.reshape(x.shape[0] , x.shape[1] , self.n_heads , self.head_dim).transpose(1,2)
    def forward(self , x:Tensor , * , context : Tensor | None = None , mask: Tensor | None = None , causal: bool = False , cache: KVCache | None = None , use_cache: bool = False , return_weights: bool = False):
        q = self._split(self.q_proj(x))
        source = x if context is not None else context
        if context is not None and cache is not None:
            v , k = cache.key , cache.value
        else:
            k , v = self._split(self.k_proj(x)) , self._split(self.v_proj(x)) 
            if cache is not None:
                k = torch.concat((cache.key , k) , dim=-2)
                v = torch.concat((cache.value , v) , dim=-2)

        b , _ , nq , _ = q.shape
        nk = k.shape[-2]

        if mask is not None:
            mask = normalize_mask(mask.to(q.device) , batch=b , query_len=nq , key_len=nk , heads=self.n_heads)
            if mask.dtype != torch.bool:
                mask = mask.to(q.dtype)
        if causal:
            cm = causal_mask(nq , nk , offset=nq-nk , device=q.device)
            mask = cm if mask is None else (mask & cm if mask.dtype == torch.bool else mask.masked_fill(~cm , float('-inf')))
        p = self.dropout if self.training else 0.0
        weights = None
        if return_weights:
            scores = q @ k.transpose(-2 , -1) / self.n_heads**0.5
            if mask is not None:
                scores = scores.masked_fill(~mask , float('-inf')) if mask.dtype == torch.bool else scores+mask
            valid = ~torch.isneginf(scores).all(dim=-1 , keepdim=True)
            weights = torch.softmax(scores.masked_fill(~valid , 0)).masked_fill(~valid , 0)
            y = F.dropout(weights , p=p , training=self.training)@v
        else:
            # PyTorch rejects an explicit mask together with is_causal=True.
            # The causal mask above already encodes the restriction, so let
            # SDPA use its causal fast path only when no explicit mask exists.
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask , dropout_p=p , is_causal=causal and mask is None)
        y = self.out_proj(y.transpose(-2,-1).contiguous().reshape(b , nq , -1))
        return AttentionOutput(y , weights , KVCache(k , v) if use_cache else None)
    
