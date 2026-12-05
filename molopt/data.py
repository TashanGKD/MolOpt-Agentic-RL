"""Dataset data structures and JSONL I/O for MolOpt-Agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MolOptTask:
    """A single multi-objective lead-optimization task."""

    task_id: str
    seed_smiles: str
    seed_qed: float
    seed_logp: float
    seed_sa: float
    seed_mw: float
    seed_alerts: tuple[str, ...]
    target_qed: float = 0.80
    min_tanimoto: float = 0.40
    logp_min: float = 1.0
    logp_max: float = 3.5
    max_sa: float = 3.5
    source: str = "curated"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seed_alerts"] = list(self.seed_alerts)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MolOptTask":
        return cls(
            task_id=str(data["task_id"]),
            seed_smiles=str(data["seed_smiles"]),
            seed_qed=float(data["seed_qed"]),
            seed_logp=float(data["seed_logp"]),
            seed_sa=float(data["seed_sa"]),
            seed_mw=float(data["seed_mw"]),
            seed_alerts=tuple(data.get("seed_alerts") or ()),
            target_qed=float(data.get("target_qed", 0.80)),
            min_tanimoto=float(data.get("min_tanimoto", 0.40)),
            logp_min=float(data.get("logp_min", 1.0)),
            logp_max=float(data.get("logp_max", 3.5)),
            max_sa=float(data.get("max_sa", 3.5)),
            source=str(data.get("source", "curated")),
        )


def save_tasks_jsonl(tasks: list[MolOptTask], path: str | Path) -> None:
    """Write tasks to a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")


def load_tasks_jsonl(path: str | Path, limit: int | None = None) -> list[MolOptTask]:
    """Load tasks from a JSONL file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {source}. Run `uv run python prepare_data.py` first."
        )
    tasks: list[MolOptTask] = []
    with source.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            tasks.append(MolOptTask.from_dict(json.loads(stripped)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks
