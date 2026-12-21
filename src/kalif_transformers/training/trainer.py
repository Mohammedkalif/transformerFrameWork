from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Callable
import math
import torch
from torch import Tensor, nn
from .history import TrainingHistory
from .losses import CrossEntropy
from ..utils.mode import temporary_eval
from ..utils.random import capture_rng, restore_rng
from ..config import TransformerConfig, positive_integer
from ..serialization.io import encode_config, load_restricted


@dataclass
class TrainerConfig:
    epochs: int = 1
    device: str = "cpu"
    precision: str = "fp32"
    accumulation_steps: int = 1
    max_grad_norm: float | None = 1.0
    log_every: int = 10

    def validate(self) -> None:
        positive_integer("epochs", self.epochs)
        positive_integer("accumulation_steps", self.accumulation_steps)
        if not isinstance(self.log_every, int) or self.log_every < 0:
            raise ValueError("invalid epochs, accumulation_steps or log_every")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16 or bf16")
        if self.precision == "fp16" and torch.device(self.device).type != "cuda":
            raise ValueError("fp16 training requires CUDA; use bf16 or fp32 on CPU")
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be positive")


class Callback:
    def on_event(self, event: str, trainer, data: dict) -> None:
        pass


class CheckpointCallback(Callback):
    def __init__(self, directory, *, every_epoch: int = 1):
        if every_epoch <= 0:
            raise ValueError("checkpoint interval must be positive")
        self.directory = Path(directory)
        self.every_epoch = every_epoch

    def on_event(self, event: str, trainer, data: dict) -> None:
        if event == "epoch_end" and (
            data["epoch"] % self.every_epoch == 0 or data["epoch"] == trainer.config.epochs
        ):
            trainer.save_checkpoint(self.directory / "checkpoint.pt")


class PlotCallback(Callback):
    def __init__(self, directory, *, every_epoch: int = 1, every_steps: int | None = None):
        if every_epoch <= 0 or (every_steps is not None and every_steps <= 0):
            raise ValueError("plot intervals must be positive")
        self.directory = Path(directory)
        self.every_epoch = every_epoch
        self.every_steps = every_steps

    def on_event(self, event: str, trainer, data: dict) -> None:
        if (
            event == "fit_end"
            or (event == "epoch_end" and data["epoch"] % self.every_epoch == 0)
            or (
                event == "step_end"
                and self.every_steps is not None
                and data["step"] % self.every_steps == 0
            )
        ):
            import matplotlib.pyplot as plt

            self.directory.mkdir(parents=True, exist_ok=True)
            fig = trainer.history.plot(self.directory / "training_status.png")
            plt.close(fig)
            trainer.history.save(self.directory / "training_history.json")


def move_to_device(value, device):
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    return value


def default_step(model, batch, loss_fn):
    if isinstance(batch, dict):
        kwargs = dict(batch)
        targets = kwargs.pop("targets", None)
        out = model(
            **kwargs, **({"targets": targets} if loss_fn is None and targets is not None else {})
        )
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        inputs, targets = batch
        out = model(inputs, **({"targets": targets} if loss_fn is None else {}))
    else:
        raise ValueError("batch must be a mapping or (inputs, targets); otherwise supply step_fn")
    logits = out if isinstance(out, Tensor) else out.logits
    loss = loss_fn(logits, targets) if loss_fn is not None else getattr(out, "loss", None)
    if not isinstance(loss, Tensor) or loss.ndim != 0:
        raise ValueError("step requires a scalar loss")
    return loss, logits, targets


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        *,
        train_loader,
        val_loader=None,
        optimizer=None,
        scheduler=None,
        loss_fn: Callable | None = None,
        step_fn: Callable = default_step,
        metrics: dict[str, Callable] | None = None,
        callbacks: list[Callback] | None = None,
        config: TrainerConfig | None = None,
    ):
        self.config = config or TrainerConfig()
        self.config.validate()
        self.device = torch.device(self.config.device)
        self.model = model.to(self.device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.optimizer = (
            optimizer
            if optimizer is not None
            else torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        )
        model_params = {id(p) for p in self.model.parameters()}
        if any(
            id(p) not in model_params
            for group in self.optimizer.param_groups
            for p in group["params"]
        ):
            raise ValueError("optimizer parameters must belong to the device-placed model")
        self.scheduler = scheduler
        if (
            scheduler is not None
            and getattr(scheduler, "optimizer", self.optimizer) is not self.optimizer
        ):
            raise ValueError("scheduler must use the trainer optimizer")
        self.loss_fn = loss_fn.to(self.device) if isinstance(loss_fn, nn.Module) else loss_fn
        self.step_fn, self.metrics, self.callbacks = step_fn, metrics or {}, callbacks or []
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.config.precision == "fp16")
        self.history = TrainingHistory()
        self.epoch = self.global_step = 0
        self._in_epoch = False

    def _emit(self, event: str, data: dict) -> None:
        for callback in self.callbacks:
            callback.on_event(event, self, data)

    def _autocast(self):
        return torch.autocast(
            self.device.type,
            dtype=torch.float16 if self.config.precision == "fp16" else torch.bfloat16,
            enabled=self.config.precision != "fp32",
        )

    def _step(self, batch):
        batch = move_to_device(batch, self.device)
        with self._autocast():
            loss, logits, targets = self.step_fn(self.model, batch, self.loss_fn)
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            raise ValueError("step_fn must return a scalar loss, logits and targets")
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss encountered; check inputs, targets and precision")
        return loss, logits, targets

    @staticmethod
    def _batch_size(logits, targets) -> int:
        value = targets if isinstance(targets, Tensor) and targets.ndim else logits
        return value.shape[0] if isinstance(value, Tensor) and value.ndim else 1

    def _loss_weight(self, logits, targets) -> int:
        criterion = (
            self.loss_fn if self.loss_fn is not None else getattr(self.model, "loss_fn", None)
        )
        if self.step_fn is default_step and isinstance(criterion, CrossEntropy):
            return int(criterion.valid_count(targets))
        return self._batch_size(logits, targets)

    def _update(self, count: int, loss_sum: float) -> None:
        self.scaler.unscale_(self.optimizer)
        params = [
            p
            for group in self.optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        for p in params:
            p.grad.div_(count)
        if self.config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                params, self.config.max_grad_norm, error_if_nonfinite=not self.scaler.is_enabled()
            )
        old_scale = self.scaler.get_scale()
        lr = self.optimizer.param_groups[0]["lr"]
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.model.zero_grad(set_to_none=True)
        if self.scaler.get_scale() < old_scale:
            self._emit("overflow", {"loss": loss_sum / count})
            return
        if self.scheduler is not None and not isinstance(
            self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            self.scheduler.step()
        self.global_step += 1
        row = dict(step=self.global_step, loss=loss_sum / count, lr=lr, epoch=self.epoch + 1)
        self.history.record_step(**row)
        if self.config.log_every and self.global_step % self.config.log_every == 0:
            print(f"step={self.global_step} loss={row['loss']:.5f} lr={lr:.3g}")
        self._emit("step_end", row)

    def train_epoch(self) -> float:
        if self._in_epoch:
            raise RuntimeError("cannot start a nested training epoch")
        self._in_epoch = True
        try:
            self._emit("epoch_start", {"epoch": self.epoch + 1})
            return self._train_epoch()
        finally:
            self._in_epoch = False

    def _train_epoch(self) -> float:
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        total = group_loss = 0.0
        count = group_count = group_weight = 0
        for batch in self.train_loader:
            loss, logits, targets = self._step(batch)
            weight = self._loss_weight(logits, targets)
            if weight == 0:
                continue
            self.scaler.scale(loss * weight).backward()
            val = float(loss.detach())
            total += val * weight
            group_loss += val * weight
            count += weight
            group_count += 1
            group_weight += weight
            if group_count == self.config.accumulation_steps:
                self._update(group_weight, group_loss)
                group_count, group_weight, group_loss = 0, 0, 0.0
        if group_count:
            self._update(group_weight, group_loss)
        if not count:
            raise ValueError("empty training loader or no valid targets")
        return total / count

    @torch.no_grad()
    def evaluate(self, loader=None) -> dict:
        loader = self.val_loader if loader is None else loader
        if loader is None:
            raise ValueError("no evaluation loader")
        totals = {f"metric/{k}": 0.0 for k in self.metrics}
        loss_sum = 0.0
        loss_weight = count = 0
        with temporary_eval(self.model):
            for batch in loader:
                loss, logits, targets = self._step(batch)
                weight = self._loss_weight(logits, targets)
                if not weight:
                    continue
                loss_sum += float(loss) * weight
                loss_weight += weight
                examples = self._batch_size(logits, targets)
                for name, metric in self.metrics.items():
                    totals[f"metric/{name}"] += float(metric(logits, targets)) * examples
                count += examples
            if not count:
                raise ValueError("empty evaluation loader or no valid targets")
            return {"val_loss": loss_sum / loss_weight, **{k: v / count for k, v in totals.items()}}

    def fit(self) -> TrainingHistory:
        if self._in_epoch:
            raise RuntimeError("cannot call fit during a training epoch")
        self._emit("fit_start", {})
        while self.epoch < self.config.epochs:
            start = perf_counter()
            loss = self.train_epoch()
            row = {"epoch": self.epoch + 1, "train_loss": loss}
            if self.val_loader is not None:
                row.update(self.evaluate())
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(row.get("val_loss", loss))
            self.epoch += 1
            row["seconds"] = perf_counter() - start
            self.history.record_epoch(**row)
            self._emit("epoch_end", row)
        self._emit("fit_end", {})
        return self.history

    def _model_config(self):
        config = getattr(self.model, "config", None)
        if isinstance(config, TransformerConfig):
            try:
                return encode_config(config)
            except TypeError:
                # Custom Python modules are reconstructed by the caller.
                return None
        return None

    def save_checkpoint(self, path) -> None:
        if self._in_epoch:
            raise RuntimeError("checkpoints are supported at epoch boundaries only")
        state = dict(
            model=self.model.state_dict(),
            model_config=self._model_config(),
            optimizer=self.optimizer.state_dict(),
            scheduler=None if self.scheduler is None else self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            epoch=self.epoch,
            step=self.global_step,
            history=self.history.state_dict(),
            rng=capture_rng(),
            format_version=1,
        )
        generator = getattr(self.train_loader, "generator", None)
        state["loader_rng"] = None if generator is None else generator.get_state()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            tmp = Path(file.name)
        try:
            torch.save(state, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def load_checkpoint(self, path) -> None:
        if self._in_epoch:
            raise RuntimeError("checkpoints are supported at epoch boundaries only")
        state = load_restricted(path)
        if state.get("format_version") != 1:
            raise ValueError("unsupported checkpoint version")
        if (state["scheduler"] is None) != (self.scheduler is None):
            raise ValueError("checkpoint scheduler presence differs from trainer")
        if state.get("model_config") is not None and state["model_config"] != self._model_config():
            raise ValueError("checkpoint model configuration differs from the trainer model")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch, self.global_step = state["epoch"], state["step"]
        self.history.load_state_dict(state["history"])
        restore_rng(state["rng"])
        generator = getattr(self.train_loader, "generator", None)
        if generator is not None and state["loader_rng"] is not None:
            generator.set_state(state["loader_rng"])
