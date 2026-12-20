from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable
import torch
from torch import Tensor, nn
from .history import TrainingHistory
from ..utils.random import capture_rng, restore_rng


@dataclass
class TrainerConfig:
    epochs: int = 1
    device: str = "cpu"
    precision: str = "fp32"
    accumulation_steps: int = 1
    max_grad_norm: float | None = 1.0
    log_every: int = 10

    def validate(self) -> None:
        if self.epochs <= 0 or self.accumulation_steps <= 0 or self.log_every < 0:
            raise ValueError("invalid epochs, accumulation_steps or log_every")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16 or bf16")
        if self.precision == "fp16" and torch.device(self.device).type != "cuda":
            raise ValueError("fp16 training requires CUDA; use bf16 or fp32 on CPU")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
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
        if event == "fit_end" or (event == "epoch_end" and data["epoch"] % self.every_epoch == 0):
            trainer.save_checkpoint(self.directory / "checkpoint.pt")


class PlotCallback(Callback):
    def __init__(self, directory, *, every_epoch: int = 1, every_steps: int | None = None):
        if every_epoch <= 0 or (every_steps is not None and every_steps <= 0):
            raise ValueError("plot intervals must be positive")
        self.directory = Path(directory)
        self.every_epoch = every_epoch
        self.every_steps = every_steps

    def on_event(self, event: str, trainer, data: dict) -> None:
        if event == "fit_end" or (event == "epoch_end" and data["epoch"] % self.every_epoch == 0) or (event == "step_end" and self.every_steps is not None and data["step"] % self.every_steps == 0):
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
        out = model(**kwargs, **({"targets": targets} if loss_fn is None and targets is not None else {}))
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        inputs, targets = batch
        out = model(inputs, **({"targets": targets} if loss_fn is None else {}))
    else:
        raise ValueError("batch must be a mapping or (inputs, targets); otherwise supply step_fn")
    logits = out if isinstance(out, Tensor) else out.logits
    loss = loss_fn(logits, targets) if loss_fn is not None else getattr(out, "loss", None)
    if loss is None or loss.ndim != 0:
        raise ValueError("step requires a scalar loss")
    return loss, logits, targets


class Trainer:
    def __init__(self, model: nn.Module, *, train_loader, val_loader=None, optimizer=None,
                 scheduler=None, loss_fn: Callable | None = None, step_fn: Callable = default_step,
                 metrics: dict[str, Callable] | None = None, callbacks: list[Callback] | None = None,
                 config: TrainerConfig | None = None):
        self.config = config or TrainerConfig()
        self.config.validate()
        self.device = torch.device(self.config.device)
        self.model = model.to(self.device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.optimizer = optimizer if optimizer is not None else torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        model_params = {id(p) for p in self.model.parameters()}
        if any(id(p) not in model_params for group in self.optimizer.param_groups for p in group["params"]):
            raise ValueError("optimizer parameters must belong to the device-placed model")
        self.scheduler = scheduler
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
        return torch.autocast(self.device.type, dtype=torch.float16 if self.config.precision == "fp16" else torch.bfloat16, enabled=self.config.precision != "fp32")

    def _step(self, batch):
        batch = move_to_device(batch, self.device)
        with self._autocast():
            return self.step_fn(self.model, batch, self.loss_fn)

    def _update(self, count: int, loss_sum: float) -> None:
        self.scaler.unscale_(self.optimizer)
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad.div_(count)
        if self.config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        old_scale = self.scaler.get_scale()
        lr = self.optimizer.param_groups[0]["lr"]
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.get_scale() < old_scale:
            self._emit("overflow", {"loss": loss_sum/count})
            return
        if self.scheduler is not None:
            self.scheduler.step()
        self.global_step += 1
        row = dict(step=self.global_step, loss=loss_sum/count, lr=lr, epoch=self.epoch+1)
        self.history.record_step(**row)
        if self.config.log_every and self.global_step % self.config.log_every == 0:
            print(f"step={self.global_step} loss={row['loss']:.5f} lr={lr:.3g}")
        self._emit("step_end", row)

    def train_epoch(self) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = group_loss = 0.0
        count = group_count = 0
        for batch in self.train_loader:
            loss, _, _ = self._step(batch)
            self.scaler.scale(loss).backward()
            val = float(loss.detach())
            total += val
            group_loss += val
            count += 1
            group_count += 1
            if group_count == self.config.accumulation_steps:
                self._update(group_count, group_loss)
                group_count, group_loss = 0, 0.0
        if group_count:
            self._update(group_count, group_loss)
        if not count:
            raise ValueError("empty training loader")
        return total/count

    @torch.no_grad()
    def evaluate(self, loader=None) -> dict:
        loader = self.val_loader if loader is None else loader
        if loader is None:
            raise ValueError("no evaluation loader")
        was_training = self.model.training
        self.model.eval()
        totals, count = {"val_loss": 0.0, **{f"metric/{k}": 0.0 for k in self.metrics}}, 0
        try:
            for batch in loader:
                loss, logits, targets = self._step(batch)
                totals["val_loss"] += float(loss)
                for name, metric in self.metrics.items():
                    totals[f"metric/{name}"] += float(metric(logits, targets))
                count += 1
            if not count:
                raise ValueError("empty evaluation loader")
            return {k: v/count for k, v in totals.items()}
        finally:
            self.model.train(was_training)

    def fit(self) -> TrainingHistory:
        self._emit("fit_start", {})
        while self.epoch < self.config.epochs:
            start = perf_counter()
            self._emit("epoch_start", {"epoch": self.epoch+1})
            self._in_epoch = True
            try:
                loss = self.train_epoch()
            finally:
                self._in_epoch = False
            row = {"epoch": self.epoch+1, "train_loss": loss}
            if self.val_loader is not None:
                row.update(self.evaluate())
            self.epoch += 1
            row["seconds"] = perf_counter()-start
            self.history.record_epoch(**row)
            self._emit("epoch_end", row)
        self._emit("fit_end", {})
        return self.history

    def save_checkpoint(self, path) -> None:
        if self._in_epoch:
            raise RuntimeError("checkpoints are supported at epoch boundaries only")
        state = dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                     scheduler=None if self.scheduler is None else self.scheduler.state_dict(), scaler=self.scaler.state_dict(),
                     epoch=self.epoch, step=self.global_step, history=self.history.state_dict(), rng=capture_rng(), format_version=1)
        generator = getattr(self.train_loader, "generator", None)
        state["loader_rng"] = None if generator is None else generator.get_state()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name+".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def load_checkpoint(self, path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("unsupported checkpoint version")
        if (state["scheduler"] is None) != (self.scheduler is None):
            raise ValueError("checkpoint scheduler presence differs from trainer")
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
