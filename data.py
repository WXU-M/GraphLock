#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Dataset loading utilities.

This project trains on preprocessed folds produced by `preprocess_mol_multitask.py`.
`main.py` expects that:
  - `load_dataset(name, root)` returns an indexable dataset
  - Each item is a PyG `Data` with a multi-task label vector in `Data.y`

This file adds support for the Odor (OpenPOM curated GS+Leffingwell) multi-label dataset
while keeping the existing MoleculeNet / OGB loaders intact.
"""

from __future__ import annotations

import csv
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import torch
from torch_geometric.datasets import MoleculeNet
from ogb.graphproppred import PygGraphPropPredDataset


# -------------------------
# Odor (OpenPOM) dataset
# -------------------------
DEFAULT_ODOR_URL = (
    "https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/"
    "curated_GS_LF_merged_4983.csv"
)


@dataclass
class SimpleListDataset:
    """Minimal dataset wrapper that works with PyG DataLoader.

    PyG's DataLoader only requires `__len__` and `__getitem__`.
    """

    data_list: list
    tasks: Optional[List[str]] = None
    raw_path: Optional[str] = None

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int):
        return self.data_list[idx]


def _download_if_needed(url: str, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return
    print(f"[Odor] Downloading: {url}")
    print(f"[Odor] To: {dst_path}")
    urllib.request.urlretrieve(url, str(dst_path))


def _infer_smiles_col(fieldnames: Sequence[str], candidates: Sequence[str]) -> str:
    lower_map = {c.lower(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(
        f"Cannot find SMILES column. Tried candidates={list(candidates)} in columns={fieldnames[:20]}..."
    )


def _to_float_or_nan(x) -> float:
    if x is None:
        return float("nan")
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "na", "none", "null"}:
        return float("nan")
    if s.lower() in {"true", "false"}:
        return 1.0 if s.lower() == "true" else 0.0
    try:
        return float(s)
    except Exception:
        return float("nan")


def _resolve_odor_csv_path(root: str, url: str) -> Path:
    """Resolve which odor CSV to use.

    Priority:
      1) If root/odor/raw/<name(url)> exists -> use it
      2) Else if root/odor/raw/ has any *.csv -> use the first (sorted)
      3) Else download from `url` -> root/odor/raw/<name(url)>
    """

    root_path = Path(root)
    raw_dir = root_path / "odor" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    preferred = raw_dir / Path(url).name
    if preferred.exists() and preferred.stat().st_size > 0:
        return preferred

    # If preprocessing used a custom URL, it may have a different filename.
    csvs = sorted(raw_dir.glob("*.csv"))
    if csvs:
        return csvs[0]

    _download_if_needed(url, preferred)
    return preferred


def load_odor_dataset(
    root: str,
    url: str = DEFAULT_ODOR_URL,
    smiles_col_candidates: Sequence[str] = ("nonStereoSMILES", "smiles", "SMILES"),
    ignore_cols: Sequence[str] = ("descriptors", "descriptor", "Descriptors", "Descriptor"),
    with_hydrogen: bool = False,
    kekulize: bool = False,
) -> SimpleListDataset:
    """Load the curated odor multi-label dataset from a CSV and convert SMILES -> PyG Data.

    Each graph's `Data.y` is a float tensor of shape [T] (T = number of label columns).
    Task order follows the CSV column order excluding SMILES + ignore_cols.

    A lightweight cache is written to:
      root/odor/processed/<csv_stem>_pyg_graphs.pt
    """

    csv_path = _resolve_odor_csv_path(root=root, url=url)
    cache_path = (
        Path(root) / "odor" / "processed" / f"{csv_path.stem}_pyg_graphs.pt"
    )

    if cache_path.exists() and cache_path.stat().st_size > 0:
        obj = torch.load(cache_path, map_location="cpu",weights_only=False)
        return SimpleListDataset(
            data_list=obj["data_list"],
            tasks=obj.get("tasks"),
            raw_path=obj.get("raw_path"),
        )

    try:
        from torch_geometric.utils import from_smiles
    except Exception as e:
        raise RuntimeError(
            "Failed to import torch_geometric.utils.from_smiles. "
            "Ensure torch-geometric is installed and compatible with your environment."
        ) from e

    # RDKit is required for SMILES -> graph conversion
    try:
        import rdkit  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Odor dataset loading requires RDKit (SMILES -> molecular graphs). "
            "Please install RDKit (e.g., via conda-forge) and retry."
        ) from e

    data_list = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        fieldnames = list(reader.fieldnames)

        smiles_col = _infer_smiles_col(fieldnames, smiles_col_candidates)
        ignore_set = {c.lower() for c in ignore_cols} | {smiles_col.lower()}
        task_cols = [c for c in fieldnames if c.lower() not in ignore_set]
        if len(task_cols) == 0:
            raise ValueError(
                f"No task columns found after excluding smiles_col={smiles_col} and ignore_cols={list(ignore_cols)}"
            )

        for idx, row in enumerate(reader):
            smiles = (row.get(smiles_col) or "").strip()
            d = from_smiles(smiles, with_hydrogen=with_hydrogen, kekulize=kekulize)

            y = [_to_float_or_nan(row.get(c)) for c in task_cols]
            d.y = torch.tensor(y, dtype=torch.float32)  # [T]
            d.raw_id = int(idx)
            data_list.append(d)

    print(
        f"[Odor] Loaded {len(data_list)} molecules, tasks={len(task_cols)}, smiles_col='{smiles_col}'."
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"data_list": data_list, "tasks": task_cols, "raw_path": str(csv_path)},
        cache_path,
    )

    return SimpleListDataset(data_list=data_list, tasks=task_cols, raw_path=str(csv_path))


# -------------------------
# Unified loader
# -------------------------

def load_dataset(name: str, root: str):
    name_l = name.lower()
    if name_l in ["tox21", "sider"]:
        return MoleculeNet(root=root, name=name_l.upper())
    if name_l in ["ogbg-molpcba", "molpcba", "pcba"]:
        return PygGraphPropPredDataset(name="ogbg-molpcba", root=root)
    if name_l in ["odor", "openpom-odor", "openpom", "gs-lf", "gs_lf"]:
        return load_odor_dataset(root=root)
    raise ValueError(f"Unsupported dataset: {name}")
