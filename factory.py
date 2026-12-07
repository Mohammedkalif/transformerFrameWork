from attentionMachanism import attention
from positionalEncoding import positionalEncoding
from LayerNorm import LayerNorm
from FeedForwardNN import MLP
import torch
import torch.nn as nn

# class attentionFactory:
#     @staticmethod
#     def create(attentionType):
#         options = {
            
#         }

class positionalEncodingFactory:
    options = {
                "sinusoidal" : positionalEncoding.SinudoinalPositionalEncoding,
                "learned" : positionalEncoding.LearnedPositionalEncodig
            }
    @classmethod
    def create(cls, peType, **kwargs):   
        try:
            component = cls.options[peType]
        except KeyError:
            raise ValueError(f"Unknown parameter {peType}."
                             f"Select from {list(positionalEncodingFactory.options)}")
        return component(**kwargs)
    @classmethod
    def availableOptions(cls):
        return list(cls.options)

class LayerNormFactory:
    def create(**kwargs):
        component = LayerNorm(**kwargs)
        return component
    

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
        return MLP(activeFunct = component , **kwargs)

    @classmethod
    def availableOptions(cls):
        return list(cls.activeFunctOption)

