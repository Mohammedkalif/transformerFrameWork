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
                             f"Select from {list(positionalEncodingFactory.option)}")
        return component(**kwargs)
    @classmethod
    def availableOptions(cls):
        return list(cls.options)

class FeedForwardNNfactory:
    activeFunctOption = {
        "RELU" : nn.ReLU,
        "GELU" : nn.GELU,
        "SILU" : nn.SiLU
    }
    @classmethod
    def create(cls , dModle , activeFunct = "GELU" , bias=True , dropout=0.1):
        activeFunct = activeFunct.upper()
        try:
            component = cls.activeFunctOption[activeFunct]
        except KeyError:
            raise ValueError(f"Unknown parameter {activeFunct}."
                             f"Select from {list(cls.activeFunctOption)}")
        return MLP(dModle , component , bias , dropout)

    @classmethod
    def availableOpitons(cls):
        return list(cls.activeFunctOption)

