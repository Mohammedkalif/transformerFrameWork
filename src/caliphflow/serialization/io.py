import json
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import torch
from packaging.specifiers import SpecifierSet

try:
    from safetensors.torch import save_file, load_file
except ImportError:  # Keep core model imports usable without the optional serializer.
    save_file = load_file = None
from ..config import BlockConfig, StackConfig, TransformerConfig, ComponentSpec
from .._version import __version__
from ..registry import independent_config

FORMAT_VERSION = 1
FRAMEWORK_VERSION = __version__
_CHECKPOINT_TORCH = SpecifierSet(">=2.10.0,!=2.14.*")
_TYPES = {c.__name__: c for c in (BlockConfig, StackConfig, TransformerConfig, ComponentSpec)}


def load_restricted(path):
    """Read a trusted PyTorch checkpoint, including when running directly from source."""
    if torch.__version__ not in _CHECKPOINT_TORCH:
        raise RuntimeError(f"Checkpoint loading requires PyTorch {_CHECKPOINT_TORCH}")
    return torch.load(path, map_location="cpu", weights_only=True)


def encode_config(value: Any) -> Any:
    if type(value).__name__ in _TYPES and type(value) is _TYPES[type(value).__name__]:
        return {
            "__type__": type(value).__name__,
            **{f.name: encode_config(getattr(value, f.name)) for f in fields(value)},
        }
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [encode_config(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [encode_config(v) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"__dict__": {k: encode_config(v) for k, v in value.items()}}
    raise TypeError(
        f"Cannot serialize {type(value).__name__}; use registered ComponentSpec or supply config explicitly when loading weights"
    )


def decode_config(value: Any) -> Any:
    if isinstance(value, list):
        return [decode_config(v) for v in value]
    if isinstance(value, dict):
        if "__type__" in value:
            if value["__type__"] not in _TYPES:
                raise ValueError("unknown configuration type")
            return _TYPES[value["__type__"]](
                **{k: decode_config(v) for k, v in value.items() if k != "__type__"}
            )
        if "__tuple__" in value:
            return tuple(decode_config(v) for v in value["__tuple__"])
        if "__dict__" in value:
            return {k: decode_config(v) for k, v in value["__dict__"].items()}
        raise ValueError("invalid configuration object")
    return value


def save_config(config: TransformerConfig, path) -> None:
    config.validate()
    data = encode_config(config)
    contents = json.dumps(data, indent=2, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def load_config(path) -> TransformerConfig:
    config = decode_config(json.loads(Path(path).read_text(encoding="utf-8")))
    if not isinstance(config, TransformerConfig):
        raise ValueError("expected TransformerConfig")
    config.validate()
    return config


def _write_pretrained(model, path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    config_error = None
    try:
        save_config(model.config, path / "config.json")
    except (TypeError, ValueError) as exc:
        config_error = str(exc)
        (path / "config.json").unlink(missing_ok=True)
    state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    if save_file is None:
        torch.save(state, path / "model.pt")
        weights_file = "model.pt"
    else:
        save_file(state, str(path / "model.safetensors"))
        weights_file = "model.safetensors"
    metadata = dict(
        format_version=FORMAT_VERSION,
        framework_version=FRAMEWORK_VERSION,
        config_saved=config_error is None,
        config_error=config_error,
        weights_file=weights_file,
        dtypes={k: str(v.dtype).removeprefix("torch.") for k, v in state.items()},
        frozen=[name for name, p in model.named_parameters() if not p.requires_grad],
    )
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_pretrained(model, path) -> None:
    """Stage a complete export before replacing any files in the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".caliphflow-", dir=path.parent) as staging:
        staging = Path(staging)
        _write_pretrained(model, staging)
        path.mkdir(parents=True, exist_ok=True)
        for file in staging.iterdir():
            if file.name != "metadata.json":
                file.replace(path / file.name)
        if not (staging / "metadata.json").is_file():
            raise RuntimeError("missing serialization metadata")
        metadata = json.loads((staging / "metadata.json").read_text(encoding="utf-8"))
        if not metadata["config_saved"]:
            (path / "config.json").unlink(missing_ok=True)
        (staging / "metadata.json").replace(path / "metadata.json")


def load_pretrained(path, *, model_class=None, config=None, map_location="cpu", strict=True):
    from ..models.transformer import Transformer

    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported model serialization format version")
    if config is None:
        if not metadata["config_saved"]:
            raise ValueError(f"Pass the original config explicitly: {metadata['config_error']}")
        config = load_config(path / "config.json")
    else:
        config = independent_config(config)
    weights_file = metadata.get("weights_file", "model.safetensors")
    if weights_file not in ("model.safetensors", "model.pt"):
        raise ValueError("unsupported weights_file in model metadata")
    weights_path = path / weights_file
    if weights_file.endswith(".safetensors"):
        if load_file is None:
            raise ImportError(
                "Loading this checkpoint requires safetensors; install it with `pip install safetensors`."
            )
        state = load_file(str(weights_path), device="cpu")
    else:
        state = load_restricted(weights_path)
    model = (model_class or Transformer)(config).to(map_location)
    if metadata.get("framework_version") == "0.1.0":
        # Version 0.1 constructed unused cross-attention norms in every block.
        # Drop only those obsolete entries, retaining strict checks elsewhere.
        expected = model.state_dict()
        state = {
            name: value
            for name, value in state.items()
            if name in expected or not name.endswith((".norm_cross.weight", ".norm_cross.bias"))
        }
    for name, p in model.named_parameters():
        if name in state and p.dtype != state[name].dtype:
            p.data = p.data.to(state[name].dtype)
    for name, b in model.named_buffers():
        if name in state and b.dtype != state[name].dtype:
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, b.to(state[name].dtype))
    model.load_state_dict(state, strict=strict)
    for name, p in model.named_parameters():
        if name in metadata.get("frozen", []):
            p.requires_grad_(False)
    model.eval()
    return model
