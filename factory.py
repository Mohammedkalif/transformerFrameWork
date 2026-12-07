from attentionMachanism import attention
from positionalEncoding import positionalEncoding
from LayerNorm import LayerNorm
from FeedForwardNN import MLP
import torch
import torch.nn as nn

class attentionFactory:
    options = {
                "self" : attention.attentionMachanism,
                "cross" : attention.attentionMachanism,
                "causal" : attention.CasualSelfAttention
            }
    @classmethod
    def create(cls , attentionType , **kwargs):
        attentionType = attentionType.lower()
        try:
            component  = cls.options[attentionType]
        except KeyError:
            raise ValueError(f"Unknown parameter {attentionType}."
                             f"Select from {list(cls.options)}")
        return component(**kwargs)
    @classmethod
    def availableOptions(cls):
        return list(cls.options)
    


class positionalEncodingFactory:
    options = {
                "sinusoidal" : positionalEncoding.SinudoinalPositionalEncoding,
                "learned" : positionalEncoding.LearnedPositionalEncodig
            }
    @classmethod
    def create(cls, peType, **kwargs):  
        peType = peType.lower()
        try:
            component = cls.options[peType]
        except KeyError:
            raise ValueError(f"Unknown parameter {peType}."
                             f"Select from {list(cls.options)}")
        return component(**kwargs)
    @classmethod
    def availableOptions(cls):
        return list(cls.options)

class LayerNormFactory:
    @staticmethod
    def create(**kwargs):
        return LayerNorm.LayerNorm(**kwargs)
    

class FeedForwardNNfactory:
    activeFunctOption = {
        "RELU" : nn.ReLU,
        "GELU" : nn.GELU,
        "SILU" : nn.SiLU
    }
    @classmethod
    def create(cls , activeFunct = "GELU" , **kwargs):
        activeFunct = activeFunct.upper()
        try:
            component = cls.activeFunctOption[activeFunct]
        except KeyError:
            raise ValueError(f"Unknown parameter {activeFunct}."
                             f"Select from {list(cls.activeFunctOption)}")
        return MLP.MLP(activeFunct = component , **kwargs)

    @classmethod
    def availableOptions(cls):
        return list(cls.activeFunctOption)

