from dataclasses import dataclass

@dataclass
class TransformerConfiguration:
    vocabSize : int
    dModel : int
    nHead : int
    nLayers : int
    maxLen : int

    #Defualt but overided if needed
    peType : str = "learned"
    activeFunc : str = "GELU"
    normFirst : bool = True
    bias : bool = True
    dropout : float = 0.1

    def __post_init__(self):
        assert self.dModel%self.nHead == 0
