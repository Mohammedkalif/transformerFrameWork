# Classify text with a bidirectional encoder

Give each word an integer ID and reserve zero for padding. A projection head
pools the valid hidden states into one vector per sentence. Cross-entropy takes
one integer class label per row. This example runs one update and returns one
prediction per sentence.

```python
import torch
from caliphflow import StackConfig, Transformer, TransformerConfig

vocab = {"good": 1, "film": 2, "poor": 3}
rows = [[vocab[w] for w in text.split()] for text in ("good film", "poor")]
tokens = torch.nn.utils.rnn.pad_sequence(
    [torch.tensor(row) for row in rows],
    batch_first=True,
    padding_value=0,
)
model = Transformer(
    TransformerConfig(
        encoder=StackConfig(d_model=16, n_heads=2, n_layers=1),
        src_vocab_size=4,
        head="projection",
        num_classes=2,
        loss="cross_entropy",
    )
)
mask = tokens.ne(0)
optimizer = torch.optim.AdamW(model.parameters())
model(tokens, padding_mask=mask, targets=torch.tensor([1, 0])).loss.backward()
optimizer.step()
model.eval()
with torch.no_grad():
    labels = model(tokens, padding_mask=mask).logits.argmax(-1)
assert labels.shape == (2,)
```
