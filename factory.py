from attentionMachanism import attention
from positionalEncoding import positionalEncoding
from LayerNorm import LayerNorm

# class attentionFactory:
#     @staticmethod
#     def create(attentionType):
#         options = {
#             "self"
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