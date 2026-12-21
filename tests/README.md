# Tests

Run `python -m pytest` from the repository root. Tests use tiny CPU models and
do not download datasets or train the saved Shakespeare model. CUDA-specific
checks skip when no GPU is available. Safetensors checks skip unless that
optional dependency is installed.

- `test_core.py`: the original notebook's framework checks, migrated to pytest.
- `test_training.py`: the original notebook's training and visualization checks.
- `test_components.py`: position encodings, grouped attention, normalization,
  feed-forward variants, pooling, and image/continuous embeddings.
- `test_reliability.py`: accumulation, reproducible resume, validation, generation,
  serialization failures, and compatibility adapters.
- `test_model_contracts.py` covers configuration snapshots, component ownership,
  custom block arguments, loss functions, positional IDs and caching.
- `test_execution_contracts.py` covers mixed modes, epoch boundaries, generation
  logits and CUDA training, export and resume.
- `test_release.py` checks imports and restricted checkpoint loading.
- `check_wheel.py` checks the final wheel for duplicate files and imports every
  installed module. Run `python -I /path/to/tests/check_wheel.py /path/to/dist/*.whl`
  outside the checkout after installing the wheel in a clean environment.
- `notebooks/`: the original notebooks, retained for interactive experimentation.

Install `.[dev]` to run the full CPU suite, including plots and safetensors.
Notebook execution is intentionally separate from test discovery because the
Shakespeare notebook runs a long training job.
