# Kalif Transformers 0.2.0 release verification

Reviewed against `87ddd76` on 21 December 2026. The working tree already had
the obsolete source files and duplicate root notebooks removed. The two notebooks
in `tests/notebooks/` had local edits and were left untouched. All existing
pytest cases remain in place.

**188 tests passed with no skips and 91% statement coverage** on Python 3.10.13
and PyTorch 2.10.0+cu130 with an NVIDIA GeForce RTX 2050. This includes 77 new
cases. Before the corresponding fixes, the new model and execution suites
exposed 20 and 14 failing cases respectively. Some cases exercise the same
defect with different inputs.

The CPU runs on Python 3.10.13 with PyTorch 2.10.0 and Python 3.12.13 with
PyTorch 2.12.0+cpu each passed 184 tests with four CUDA-only skips. The
Python 3.12 coverage run also measured 91%. Both clean environments passed
dependency checks, imported all installed modules and ran all four examples
from `/tmp` with Python isolated mode. These were local checks of the CI
combinations. The hosted GitHub Actions workflow was not run.

## Findings and changes

Source paths below are relative to `src/kalif_transformers/` unless marked
as repository files. The [README](README.md) describes the resulting contracts.
The [test guide](tests/README.md) lists the regression suites.

### 1. Duplicate modules and packaging

Old modules repeated registrations, referred to removed types and collided by
case. Preserved deletion of `model/{block,stacks,transformer}.py` and the obsolete
`components/{attention/attention,embeddings/embeddings,normalization/LayerNorm,feedforward/MLP}.py`.
Restricted setuptools discovery to regular packages in `pyproject.toml`.
`.github/workflows/ci.yml` now runs [check_wheel.py](tests/check_wheel.py)
against the installed wheel. [test_release.py](tests/test_release.py) checks imports and registry identities.

**Passed.** Both archives contain the same 43 package Python files. Every module
imported successfully and each built-in registration points at its active class.
Use the public package exports or `models/`. The four intentional root compatibility
wrappers remain available from source. The obsolete internal paths are unsupported.

### 2. Lint and formatting

The reported lint results included obsolete files and historical notebooks.
Both checks already passed on the incoming working tree. Retained the existing
`pyproject.toml` notebook exclusion and full-repository CI commands, formatted
the changed Python files, and kept active lint rules enabled.

**Passed.** Ruff 0.17.8 found no lint errors and verified all 64 files in scope.
Historical notebooks are outside the lint and automated test runs.

### 3. Restricted checkpoint loading

The previous PyTorch floor allowed versions with known restricted-loader flaws.
`pyproject.toml`, `.github/workflows/ci.yml`, `serialization/io.py`,
`training/trainer.py` and repository `transformerBuilder.py` now require or
use the supported loader. The fallback model, trainer and legacy paths load on
CPU with `weights_only=True`. Only the legacy wrapper allowlists the local
configuration class. SafeTensors remains the preferred format.

**Passed.** [test_release.py](tests/test_release.py) blocks unsupported versions
before deserialization and checks all three loader calls. SafeTensors, fallback,
resume and legacy round trips passed. The minimum is 2.10.0 for
[CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)
and [CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).
The separate [2.14.x advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
also excludes that series. Training, fallback and legacy PyTorch files still
require a trusted source.

### 4. Architecture snapshots

Saving read the caller's live configuration, which could describe a different
model after mutation. `config.py` and `models/transformer.py` now separate the
architecture record, factory inputs and public configuration views. They copy
nested configurations and container values while retaining injected objects.

**Passed.** [Model tests](tests/test_model_contracts.py) mutate the source, public views,
stack, lists, block fields and nested factory arguments. A RoPE round trip
preserved the saved architecture and logits. Editing `model.config` no longer
changes future exports. Injected modules remain live references during normal
construction.

### 5. Custom block defaults

Custom factories saw stack defaults even when individual blocks overrode them.
`models/stacks.py` resolves per-layer arguments and keeps delegated configurations
consistent. `registry.py` applies explicit component arguments last. Named
`d_ff` and `norm_style` parameters opt in without adding arguments to old
forwarding wrappers.

**Passed.** [Model tests](tests/test_model_contracts.py) cover heterogeneous blocks,
zero dropout, explicit registered overrides, delegating factories, defaults and
the built-in block. The precedence is explicit arguments, block, then stack.

### 6. Cached output heads

Pooling saw only the latest chunk. `interfaces.py`, `components/heads/projection.py`,
`models/transformer.py` and `generation/generator.py` now distinguish chunk-safe
heads. A pooled head rejects incoming and requested caches. Token generation
can recompute full prefixes for a custom head without a cache declaration.

**Passed.** [Model tests](tests/test_model_contracts.py) exercise all four pooling
strategies with padding, both cache entry points, normal token projections,
custom opt-in and fallback. Incremental pooling remains unsupported.

### 7. Independent model reconstruction

Reusing a configuration could attach existing parameters to a restored model.
`registry.py` and `serialization/io.py` copy the explicit configuration graph
once, check for retained modules or tensor storage, and preserve aliases inside
the restored model. Normal construction keeps its prior ownership rules.

**Passed.** [Model tests](tests/test_model_contracts.py) cover embedding, position
buffers, heads, nested pooling, loss modules, `Shared` feed-forwards, weight ties,
parameter mutation and noncopyable components. A failed independent copy raises
a clear error. Use fresh factories in this case. Functions that close over
existing model state cannot be isolated automatically.

### 8. Position IDs and custom forwards

A legacy override inherited an incompatible capability flag. `interfaces.py`
now declares `position_ids` on both abstract forwards and drops inherited
support for incompatible overrides. `models/block.py` and `models/stacks.py`
check explicit claims when wiring components. Built-in attention already
accepted the keyword.

**Passed.** [Model tests](tests/test_model_contracts.py) cover parallel blocks,
plain and position-aware attention, legacy attention subclasses, invalid flags,
and nonconsecutive RoPE and ALiBi cache positions on CPU and CUDA. Custom
implementations opt in explicitly and handle their own position semantics.

### 9. Mixed training and evaluation modes

Recursively restoring the root mode overwrote child modes. `utils/mode.py`
records each module's flag and restores it in a `finally` block. Generation,
streaming, trainer evaluation and repository `transformerBuilder.py` use the
same context through `generation/generator.py` and `training/trainer.py`.

**Passed.** [Execution tests](tests/test_execution_contracts.py) cover train, eval,
mixed descendants, exceptions, early stream closure, evaluation and legacy
generation. Close a stream explicitly when abandoning it early.

### 10. Epoch-boundary checkpoints

The guard lived in `fit()`, leaving direct epoch execution unprotected.
`training/trainer.py` now guards `train_epoch()` from the start callback
through training, rejects reentry and clears the guard on exceptions.

**Passed.** [Execution tests](tests/test_execution_contracts.py) cover both entry
points, save and load rejection, nested training, exception recovery, boundary
callbacks and resume. Direct epoch execution remains a training-only primitive.
Use `fit()` to manage the completed epoch count and validation history.

### 11. Generation logits

Beam search bypassed validation and expanded masked candidates when fewer
tokens than beams were available. `generation/generator.py` uses one validator
for all strategies and skips blocked candidates before callbacks.

**Passed.** [Execution tests](tests/test_execution_contracts.py) cover greedy,
sampling and beam decoding with finite values, NaN, positive infinity, blocked
rows, partial masks, empty vocabularies, integer tensors and malformed shapes.
Negative infinity masks tokens as long as each row retains a finite choice.

### 12. Shared embeddings

The target specification could be silently discarded. `config.py` now requires
two compatible, nonempty specifications. The source controls the shared
instance. A name and its empty `ComponentSpec` are equivalent.

**Passed.** [Model tests](tests/test_model_contracts.py) cover missing, unequal and
equivalent specifications, custom identity and restored weight ties. Use the
same injected instance or factory on both sides. Two separately allocated
embedding modules are rejected even when dimensions match.

### 13. Loss functions and factories

A zero-argument callable was invoked as a two-argument loss.
`models/transformer.py` validates inspectable direct functions against
`(logits, targets)` without calling them. Registered factories, module classes
and module instances keep their existing behavior.

**Passed.** [Model tests](tests/test_model_contracts.py) exercise rejection of a
bare zero-argument factory and equivalent results for every supported form.
Register factories by name. Native callables without inspectable signatures
are checked only when called.

## Release checklist

All 20 checks passed locally.

| # | Check | Result and evidence |
| --- | --- | --- |
| 1 | Existing suite | Pass. All 111 original cases ran, including CUDA. |
| 2 | Regression coverage | Pass. 77 added cases across three suites, plus the standalone archive check and Ruff gates. |
| 3 | Attention numerics | Pass. PyTorch reference, explicit weights, SDPA, masking and grouped projections. |
| 4 | Cache parity | Pass. Full and cached logits and generation, including CUDA RoPE and ALiBi. |
| 5 | Serialization parity | Pass. SafeTensors, restricted fallback, frozen parameters, dtypes and tied weights. |
| 6 | Custom components | Pass. Registered and injected modules, parallel blocks, argument precedence and IDs. |
| 7 | Gradient accumulation | Pass. Uneven batches and ignored labels matched full-batch updates. |
| 8 | Checkpoint resumption | Pass. Shuffled dropout training and CUDA FP16 scaler restoration. |
| 9 | Mixed modes | Pass. Exact per-module flags restored on success, failure and early closure. |
| 10 | Training visualization | Pass. `test_resume_and_visualization` produced a PNG and JSON history and checked resumed weights. |
| 11 | Examples | Pass. Decoder, encoder, encoder-decoder and vision logits had shapes `[2,8,100]`, `[2,3]`, `[2,5,120]` and `[2,10]`. |
| 12 | Saved Shakespeare models | Pass. Both directory exports and the legacy checkpoint produced finite `[1,4,65]` logits and two generated tokens. |
| 13 | Distribution contents | Pass. Source and wheel package files match, without case collisions or obsolete implementations. |
| 14 | Clean installation | Pass. A fresh virtual environment with PyTorch 2.10.0+cpu installed the wheel and serialization extra. `pip check` found no broken requirements. |
| 15 | Outside-checkout use | Pass. Python isolated mode from `/tmp` imported site-packages, ran cached inference and round-tripped the existing Shakespeare export with parity and tied weights. |
| 16 | Ruff lint | Pass. `python -m ruff check .` |
| 17 | Ruff format | Pass. `python -m ruff format --check .` |
| 18 | Dependency requirements | Pass. Wheel metadata requires `torch!=2.14.*,>=2.10.0`. CI checks the minimum and 2.12.0. |
| 19 | Documentation | Pass. README covers the new contracts, trust boundary and compatibility choices. |
| 20 | API compatibility | Pass for the supported import paths and original tests. Intentional validation and ownership changes are listed above. |

## Reproduction

Run in an environment with the development extras. The CUDA cases automatically
skip on CPU-only hosts. To verify the installed wheel, use a separate virtual
environment with compatible PyTorch and run [check_wheel.py](tests/check_wheel.py)
from outside the repository as described in the [test guide](tests/README.md).

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -v --cov=kalif_transformers --cov-report=term-missing
python samples/decoder_only.py
python samples/encoder_only.py
python samples/encoder_decoder.py
python samples/visionTransformer.py
python -m build
```

The build produced `dist/kalif_transformers-0.2.0.tar.gz` and
`dist/kalif_transformers-0.2.0-py3-none-any.whl`. No artifacts were published.
The existing model checks used `kalif_nanogpt_shakespeare/`,
`checkpoints/notebook-shakespeare/` and `kalif_nanogpt.pt`. They verify loading
and inference. Task quality and long-running training were outside this review.

