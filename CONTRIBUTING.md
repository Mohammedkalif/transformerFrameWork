# Contributing to Caliph

Clone the repository, create a virtual environment, install a compatible
PyTorch build and install the development extras from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -v -ra
python -m pytest --cov=caliphflow --cov-report=term-missing --cov-report=html
```

Run `python -m ruff format .` to apply formatting. Keep the existing src layout
and import the public package from caliphflow in examples. CPU tests use small
inputs. CUDA tests run when PyTorch sees a compatible GPU.

For a bug report include the Python, PyTorch and Caliph versions, device,
minimal configuration, expected and observed results, and the traceback.
Remove private data and credentials from reproductions.

For a new component, follow the category's forward signature and output type.
Specify supported tensor shapes, dtype, masks, ownership and cache behavior.
Register a factory, add a runnable example and cover invalid inputs. A registry
extension may be sufficient without changing the framework.

Use a short-lived branch and a focused pull request. Add a regression that
fails before each bug fix. Numerical changes should compare against a reference
or an equivalent computation. Update the relevant guides, public API reference
and changelog when behavior changes. List the checks you ran and any hardware
you could not test. Keep generated checkpoints and credentials out of commits.

The version source is src/caliphflow/_version.py. Use patch releases for fixes,
minor releases for new functionality and 1.0.0 for the stable public API. Tags
and GitHub Releases identify released commits. Publish verified distributions
without replacing an existing version.
