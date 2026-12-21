from copy import deepcopy
from inspect import signature, Parameter
from typing import Any, Callable
from torch import nn
from .config import ComponentSpec, Shared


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

    def build(self, category: str, spec: Any, *, clone: bool = False, **defaults: Any) -> nn.Module:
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
        accepted.update(explicit)
        result = factory(**accepted)
        if not isinstance(result, nn.Module):
            raise TypeError(f"{category} factory must return an nn.Module")
        return result


registry = Registry()
register_component = registry.register
