# English to German with an encoder and decoder

This CPU exercise learns two word pairs so you can check source conditioning,
teacher forcing and autoregressive inference in one run. Keep the start token
in the decoder input and the end token in the labels. The test at the end checks
memorization of these pairs, not translation quality on unseen sentences.

```python
import torch
from caliphflow import GenerationConfig, Generator, StackConfig, Transformer, TransformerConfig

torch.manual_seed(7)
# English IDs: red=1, blue=2. German IDs: BOS=1, rot=2, blau=3, EOS=4.
source = torch.tensor([[1], [2]])
target = torch.tensor([[1, 2, 4], [1, 3, 4]])
stack = StackConfig(d_model=16, n_heads=2, n_layers=1, dropout=0)
model = Transformer(
    TransformerConfig(
        encoder=stack,
        decoder=stack,
        src_vocab_size=3,
        tgt_vocab_size=5,
        max_seq_len=8,
        head="projection",
        loss="cross_entropy",
    )
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.015)
for _ in range(60):
    optimizer.zero_grad()
    output = model(source, decoder_inputs=target[:, :-1], targets=target[:, 1:])
    output.loss.backward()
    optimizer.step()
ids = Generator(model).generate(
    source,
    config=GenerationConfig(
        decoder_start_token_id=1,
        eos_token_id=4,
        max_new_tokens=2,
    ),
)
assert torch.equal(ids, target)
print(ids.tolist())
```

## From two words to Multi30K

The [experiment notebook](../../tests/translation.ipynb) loads English and
German text from `bentrevett/multi30k`, fits an 8,000-piece SentencePiece BPE
tokenizer on the training split, pads minibatches and uses -100 for padded
target labels. Its encoder and decoder share embeddings and use learned
positions. The last cells compare greedy and beam outputs and compute corpus
BLEU against held-out references. The trainer writes plots and checkpoints.

For the full experiment install Jupyter, datasets, sentencepiece, tqdm and
sacrebleu plus the plot extra. Run a copy of the notebook in a fresh working
directory: tokenizer training and callbacks write files relative to the kernel.
Dataset access is needed for the full run. Historical outputs are retained in
the notebook. The release smoke test uses the two pairs above.

## Dataset attribution

Desmond Elliott, Stella Frank, Khalil Sima’an and Lucia Specia introduced
Multi30K in 2016 and specify CC BY-NC-SA 4.0 for the dataset. Captions and
translations appearing in the notebook retain their dataset terms. Its tokenizer,
training plots and experiment outputs are separate repository artifacts. Caliph's
MIT license applies to the framework software. The Python distributions omit
the notebook, tokenizer, models and corpus.
[Original paper](https://aclanthology.org/W16-3210.pdf) ·
[Dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/) ·
[Dataset mirror](https://huggingface.co/datasets/bentrevett/multi30k)
