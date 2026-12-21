from torch import Tensor , nn
from ..config import BlockConfig
from ..interfaces import BlockCache , BlockOutput , TransformerBlock
from ..registry import registry

class Block(TransformerBlock):
    def __init__(self, config: BlockConfig , * , d_model: int , n_heads: int , dropout: float , causal: bool = False , context_dim: int | None = None):
        super().__init__()
        config.validate(d_model=d_model , n_heads=n_heads , dropout=dropout)
        heads = n_heads if config.n_heads is None else config.n_heads
        p = dropout if config.dropout is None else config.dropout
        common = dict(d_model = d_model , n_heads = heads , dropout = p)
        self.attention = registry.build("attention" , config.attention , clone=True , **common)
        self.cross_attention = None if context_dim is None else registry.build("attention" , config.attention , clone=True , **common)
        self.feedforward = registry.build("feedforward" , config.feedforward , clone=True , d_model = d_model , d_ff = config.d_ff or 4*d_model , dropout = p)
        self.norm1 = registry.build("normalization" , config.normalization , clone=True , d_model = d_model)
        self.norm2 = registry.build("normalization" , config.normalization , clone=True , d_model = d_model)
        self.norm_cross = registry.build("normalization" , config.normalization , clone=True , d_model=d_model)
        self.dropout = nn.Dropout(p)
        self.pre_norm = config.norm_style == "pre"
        self.causal = causal
        self.supports_cache = bool(getattr(self.attention , "supports_cache" , False) and (self.cross_attention is None or  getattr(self.cross_attention , "supports_cache" , False)))

    def _input(self , x: Tensor , norm: nn.Module) -> Tensor:
        return norm(x)if self.pre_norm else x

    def _residual(self , x: Tensor , y: Tensor , norm: nn.Module) -> Tensor:
        z = x+self.dropout(y)
        return z if self.pre_norm else norm(z)

    def forward(self, x, *, mask = None, memory = None, memory_mask = None, cache = None, use_cache = False, return_attentions = False):
        if (cache is None and use_cache) and not self.supports_cache:
            raise ValueError("block contains attention without cache support")
        a = self.attention(self._input(x,self.norm1) , mask = mask , causal = self.causal , cache = None if cache is None else cache.self_attention , use_cache = use_cache , return_weights = return_attentions)
        x = self._residual(x , a.hidden , self.norm1)
        cross = None
        if self.cross_attention is not None:
            if memory is None:
                raise ValueError("Cross attention block requires encoder memory")

            cross = self.cross_attention(self._input(x,self.norm_cross) , context = memory , mask = memory_mask , cache = None if cache is None else cache.cross_attention , use_cache = use_cache , return_weights = return_attentions)
            x = self._residual(x , cross.hidden , self.norm_cross)
        elif memory is not None:
            raise ValueError("decoder was constructed without cross attentoin")

        x = self._residual(x , self.feedforward(self._input(x , self.norm2)) , self.norm2)
        out_cache = BlockCache(a.cache , None if cross == None else cross.cache) if use_cache else None
        return BlockOutput(x, a.weights, None if cross is None else cross.weights , out_cache)
    
