from copy import deepcopy
from dataclasses import fields, is_dataclass
from inspect import signature, Parameter
from typing import Any, Callable
from torch import Tensor, nn, strided
from .config import ComponentSpec, Shared


def _component_state(value):
    """Identify injected modules and storage, including nested specs and Shared."""
    if isinstance(value, nn.Module):
        for module in value.modules():
            yield id(module)
            for tensor in module.parameters(recurse=False):
                yield from _component_state(tensor)
            for tensor in module.buffers(recurse=False):
                yield from _component_state(tensor)
    elif isinstance(value, Tensor):
        yield id(value)
        if value.numel() and not value.is_meta and value.layout == strided:
            yield value.device, value.untyped_storage().data_ptr()
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _component_state(getattr(value, field.name))
    elif isinstance(value, (list, tuple, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from _component_state(child)


def independent_config(config):
    """Copy the whole injection graph once, preserving aliases within this restore."""
    message = (
        "Cannot restore independent components from this config. Supply a fresh config "
        "using registered factories or independently copyable modules."
    )
    try:
        cloned = deepcopy(config)
        # A custom __deepcopy__ can return self or reuse a parameter or buffer.
        shared = not set(_component_state(config)).isdisjoint(_component_state(cloned))
    except Exception as exc:
        raise ValueError(message) from exc
    if shared:
        raise ValueError(message)
    return cloned


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, dict[str, Callable]] = {}

    def register(
        self, category: str, name: str, factory: Callable | None = None, *, replace: bool = False
    ):
        if not isinstance(category, str) or not category or not isinstance(name, str) or not name:
            raise ValueError("category and name must be nonempty strings")

        def install(fn: Callable) -> Callable:
            if not callable(fn) or isinstance(fn, nn.Module):
                raise TypeError("register a module class or factory, not an instance")
            entries = self._items.setdefault(category, {})
            if name in entries and not replace:
                raise ValueError(f"{category}:{name} is already registered")
            entries[name] = fn
            return fn

        return install if factory is None else install(factory)

    def get(self, category: str, name: str) -> Callable:
        try:
            return self._items[category][name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown {category} '{name}'. Available: {self.names(category)}"
            ) from exc

    def names(self, category: str) -> tuple[str, ...]:
        return tuple(sorted(self._items.get(category, {})))

    def build(
        self,
        category: str,
        spec: Any,
        *,
        clone: bool = False,
        _named_defaults: dict | None = None,
        **defaults: Any,
    ) -> nn.Module:
        if isinstance(spec, Shared):
            if not isinstance(spec.module, nn.Module):
                raise TypeError("Shared requires an nn.Module")
            return spec.module
        if isinstance(spec, nn.Module):
            return deepcopy(spec) if clone else spec
        if isinstance(spec, str):
            spec = ComponentSpec(spec)
        explicit = {}
        if isinstance(spec, ComponentSpec):
            explicit = spec.kwargs
            factory = self.get(category, spec.name)
        elif callable(spec):
            factory = spec
        else:
            raise TypeError(f"Invalid {category} specification: {spec!r}")
        if (
            isinstance(factory, type)
            and issubclass(factory, nn.Module)
            and factory.__init__ is nn.Module.__init__
        ):
            accepted = {}
        else:
            params = signature(factory).parameters
            wildcard = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
            accepted = {
                k: v
                for k, v in defaults.items()
                if wildcard or (k in params and params[k].kind != Parameter.POSITIONAL_ONLY)
            }
            # Extra defaults are opt-in so existing **kwargs wrappers can still
            # delegate the original constructor arguments to another component.
            for key, value in (_named_defaults or {}).items():
                if key in params and params[key].kind in (
                    Parameter.POSITIONAL_OR_KEYWORD,
                    Parameter.KEYWORD_ONLY,
                ):
                    accepted[key] = value
        accepted.update(explicit)
        result = factory(**accepted)
        if not isinstance(result, nn.Module):
            raise TypeError(f"{category} factory must return an nn.Module")
        return result


registry = Registry()
register_component = registry.register
