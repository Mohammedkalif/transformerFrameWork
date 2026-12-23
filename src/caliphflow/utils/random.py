import random
import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)


def capture_rng() -> dict:
    state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(state[0], state[1].tolist(), state[2], state[3], state[4]),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    name, values, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())
    if (
        torch.cuda.is_available()
        and state["cuda"] is not None
        and len(state["cuda"]) == torch.cuda.device_count()
    ):
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])
