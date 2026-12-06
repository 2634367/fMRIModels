"""Engines: the ways `fmm run` can run a downloaded model on this machine.

- transformers: the whole model in memory (runner.smoke). Fast, but the weights must fit.
- airllm: transformers with one decoder layer in memory at a time, streamed from disk. Runs models far bigger
  than RAM, with the same hidden states, but slowly. Llama-style checkpoints only.
- colibri: a C engine (github.com/JustVugg/colibri) for big mixture-of-experts models, run as a local
  OpenAI-style server. Text and logprobs only; only the families it ships engines for.

`choose` picks one. Only the standard library is imported here; each engine imports its own packages
inside its functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .. import runner
from . import airllm, colibri

ORDER = ("transformers", "airllm", "colibri")


@dataclass
class Choice:
    engine: str | None  # None = nothing can run it here
    why: str            # one line for the user


def can_run(engine: str, cfg, path: Path) -> tuple[bool, str]:
    """Whether `engine` can run the snapshot at `path` here, ignoring memory, and why not."""
    if engine == "transformers":
        mt = runner.model_type(path)
        return (mt is not None, "" if mt else "no transformers model_type in config.json")
    if engine == "airllm":
        return airllm.supported(path)
    if engine == "colibri":
        return colibri.supported(cfg, path)
    raise ValueError(engine)


def choose(cfg, path: Path, pref: str, need: int, budget: int, device: str) -> Choice:
    """The engine to run the snapshot at `path` with. `pref` is auto or an engine name; `need` is the weights'
    bytes and `budget` what fits in memory on `device`."""
    fits = need <= budget
    if runner.model_type(path) is None:
        return Choice(None, "not a transformers checkpoint (no model_type in config.json): its own package runs it")
    if pref != "auto":
        ok, why = can_run(pref, cfg, path)
        if not ok:
            return Choice(None, f"{pref} can't run it: {why}")
        return Choice(pref, f"{pref} (asked for)")
    reasons = []
    for e in ORDER:
        if e == "transformers" and not fits:
            reasons.append(f"transformers: weights {runner_size(need)} > ~{runner_size(budget)} usable on {device}")
            continue
        ok, why = can_run(e, cfg, path)
        if ok:
            note = "fits in memory" if e == "transformers" else f"weights {runner_size(need)} > ~{runner_size(budget)}"
            return Choice(e, f"{e} ({note})")
        reasons.append(f"{e}: {why}")
    return Choice(None, "; ".join(reasons))


def runner_size(n: int) -> str:
    return f"{n / runner.GB:.1f} GB"
