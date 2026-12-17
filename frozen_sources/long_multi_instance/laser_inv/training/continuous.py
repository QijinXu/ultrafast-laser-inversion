"""Shared EDM/RF physical losses, fail-fast updates and exact RNG resume."""
from pathlib import Path

import torch

from .task_a_single import _condition, physics_components


WEIGHTS = {"generation": 1., "curve": 1., "i0": 4., "width": 1., "sech": .5}


def loss_terms(batch, encoder, model, cavity=None, power_floors=(1e-12, 1e-12)):
    generation, clean = model.training_loss(batch["lengths_m"], _condition(batch, encoder))
    terms = {"generation": generation}
    if cavity is not None:
        terms.update(physics_components(batch, clean, cavity, power_floors))
    return terms, clean


def require_finite(value, label):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"nonfinite {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f"{label}.{index}")


def checked_update(terms, encoder, model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    require_finite(terms, "loss")
    total = sum(WEIGHTS[name] * value for name, value in terms.items())
    require_finite(total, "total loss")
    total.backward()
    parameters = [*encoder.parameters(), *model.parameters()]
    require_finite([p.grad for p in parameters], "gradient")
    optimizer.step()
    require_finite(parameters, "updated parameter")
    require_finite(optimizer.state_dict(), "optimizer")
    return {name: float(value.detach()) for name, value in {**terms, "total": total}.items()}


def save_checkpoint(path, encoder, model, optimizer, generator, metadata):
    state = {"encoder": encoder.state_dict(), "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "metadata": metadata,
             "rng_cpu": torch.get_rng_state(), "rng_data": generator.get_state(),
             "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    require_finite(state, "checkpoint")
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, encoder, model, optimizer, generator):
    state = torch.load(path, map_location="cpu", weights_only=False)
    require_finite(state, "checkpoint")
    encoder.load_state_dict(state["encoder"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng_cpu"])
    generator.set_state(state["rng_data"])
    if state["rng_cuda"]:
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["metadata"]
