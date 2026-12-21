import json
from dataclasses import fields
from pathlib import Path
from typing import Any
import torch
try:
    from safetensors.torch import save_file, load_file
except ImportError:  # Keep core model imports usable without the optional serializer.
    save_file = load_file = None
from ..config import BlockConfig, StackConfig, TransformerConfig, ComponentSpec, Shared

FORMAT_VERSION = 1
FRAMEWORK_VERSION = "0.1.0"
_TYPES = {c.__name__: c for c in (BlockConfig, StackConfig, TransformerConfig, ComponentSpec)}


def encode_config(value: Any) -> Any:
    if type(value).__name__ in _TYPES and type(value) is _TYPES[type(value).__name__]:
        return {"__type__": type(value).__name__, **{f.name: encode_config(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [encode_config(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [encode_config(v) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"__dict__": {k: encode_config(v) for k, v in value.items()}}
    raise TypeError(f"Cannot serialize {type(value).__name__}; use registered ComponentSpec or supply config explicitly when loading weights")


def decode_config(value: Any) -> Any:
    if isinstance(value, list):
        return [decode_config(v) for v in value]
    if isinstance(value, dict):
        if "__type__" in value:
            if value["__type__"] not in _TYPES:
                raise ValueError("unknown configuration type")
            return _TYPES[value["__type__"]](**{k: decode_config(v) for k, v in value.items() if k != "__type__"})
        if "__tuple__" in value:
            return tuple(decode_config(v) for v in value["__tuple__"])
        if "__dict__" in value:
            return {k: decode_config(v) for k, v in value["__dict__"].items()}
        raise ValueError("invalid configuration object")
    return value


def save_config(config: TransformerConfig, path) -> None:
    data = encode_config(config)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def load_config(path) -> TransformerConfig:
    config = decode_config(json.loads(Path(path).read_text(encoding="utf-8")))
    if not isinstance(config, TransformerConfig):
        raise ValueError("expected TransformerConfig")
    config.validate()
    return config


def save_pretrained(model, path) -> None:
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
    metadata = dict(format_version=FORMAT_VERSION, framework_version=FRAMEWORK_VERSION, config_saved=config_error is None, config_error=config_error,
                    weights_file=weights_file,
                    dtypes={k: str(v.dtype).removeprefix("torch.") for k, v in state.items()},
                    frozen=[name for name, p in model.named_parameters() if not p.requires_grad])
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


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
    model = (model_class or Transformer)(config).to(map_location)
    weights_file = metadata.get("weights_file", "model.safetensors")
    weights_path = path / weights_file
    if weights_file.endswith(".safetensors"):
        if load_file is None:
            raise ImportError("Loading this checkpoint requires safetensors; install it with `pip install safetensors`.")
        state = load_file(str(weights_path), device="cpu")
    else:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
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
