from dataclasses import dataclass, field
from pathlib import Path
import json
import math


@dataclass
class TrainingHistory:
    steps: list[dict] = field(default_factory=list)
    epochs: list[dict] = field(default_factory=list)

    def record_step(self, **values) -> None:
        self.steps.append(dict(values))

    def record_epoch(self, **values) -> None:
        self.epochs.append(dict(values))

    def state_dict(self) -> dict:
        return {"steps": list(self.steps), "epochs": list(self.epochs)}

    def load_state_dict(self, state: dict) -> None:
        self.steps, self.epochs = list(state["steps"]), list(state["epochs"])

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state_dict(), indent=2, allow_nan=False), encoding="utf-8")

    def plot(self, path=None, *, show=False):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        panels = [
            (axes[0, 0], self.steps, "step", ["loss"], "Training step loss"),
            (axes[0, 1], self.epochs, "epoch", ["train_loss", "val_loss"], "Epoch loss"),
            (axes[1, 0], self.steps, "step", ["lr"], "Learning rate"),
            (
                axes[1, 1],
                self.epochs,
                "epoch",
                sorted({k for row in self.epochs for k in row if k.startswith("metric/")}),
                "Validation metrics",
            ),
        ]
        for ax, rows, x, keys, title in panels:
            drawn = False
            for k in keys:
                points = [(r[x], r[k]) for r in rows if x in r and k in r and math.isfinite(r[k])]
                if points:
                    ax.plot(*zip(*points), label=k)
                    drawn = True
            ax.set(title=title, xlabel=x)
            ax.grid(alpha=0.2)
            if drawn:
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No data yet", transform=ax.transAxes, ha="center", va="center")
        if path is not None:
            fig.savefig(path, dpi=150)
        if show:
            plt.show()
        return fig
