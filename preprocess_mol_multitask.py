#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""preprocess_mol_multitask.py

Preprocess multi-task molecular graph datasets:
- Tox21 (MoleculeNet / PyG)
- SIDER (MoleculeNet / PyG)
- ogbg-molpcba (OGB / PyG)
- Odor (OpenPOM curated GS+Leffingwell, SMILES multi-label)  # downloaded as CSV

Pipeline:
1) Load dataset
2) Compute missing rate per task dimension (NaN ratio)
3) Pick N tasks with the fewest missing labels
4) Filter graphs: keep only those with ALL selected tasks non-NaN
5) Filter graphs: drop zero-edge graphs (edge_index has 0 edges)
6) Print how many graphs remain after each step
7) Save:
   - kept_graph_ids: indices in the full dataset AFTER all filters
   - selected_task_ids: original task indices selected
   - meta.json
   - (optional) pairwise_assoc.json

Notes on Odor dataset
---------------------
The default odor CSV source is the OpenPOM curated dataset (GoodScents + Leffingwell PMP merged).
It is downloaded from GitHub raw if not present locally.

This mode requires:
- RDKit (used by torch_geometric.utils.from_smiles)
- torch_geometric

References:
- PyG SMILES utilities (from_smiles): https://pytorch-geometric.readthedocs.io/en/latest/modules/utils.html
- OpenPOM tutorial describing the curated odor dataset: https://deepchem.io/tutorials/predict-multi-label-odor-descriptors-using-openpom/
"""

import argparse
import csv
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


DEFAULT_ODOR_URL = (
    "https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/"
    "curated_GS_LF_merged_4983.csv"
)


@dataclass
class SimpleListDataset:
    """A minimal dataset wrapper with __len__/__getitem__.

    We keep:
      - data_list: List[torch_geometric.data.Data]
      - tasks: Optional[List[str]]: task/label names in y order
      - raw_path: Optional[str]: where the CSV came from (if any)
    """

    data_list: list
    tasks: Optional[List[str]] = None
    raw_path: Optional[str] = None

    def __len__(self):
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
        f"Cannot find SMILES column. Tried candidates={list(candidates)} in columns={list(fieldnames)[:20]}..."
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


def load_odor_dataset(
    root: str,
    url: str = DEFAULT_ODOR_URL,
    smiles_col_candidates: Sequence[str] = ("nonStereoSMILES", "smiles", "SMILES"),
    ignore_cols: Sequence[str] = ("descriptors", "descriptor", "Descriptors", "Descriptor"),
    with_hydrogen: bool = False,
    kekulize: bool = False,
) -> SimpleListDataset:
    """Load the curated odor multi-label dataset from a CSV and convert SMILES -> PyG Data.

    Returns a SimpleListDataset where each item has:
      - edge_index, x, edge_attr ... (from_smiles)
      - y: float tensor of shape [T]
      - smiles: string (added by from_smiles)

    Task order is the CSV column order excluding SMILES + ignore_cols.
    """

    # Local file location
    root_path = Path(root)
    csv_path = root_path / "odor" / "raw" / Path(url).name
    _download_if_needed(url, csv_path)

    try:
        from torch_geometric.utils import from_smiles
    except Exception as e:
        raise RuntimeError(
            "Failed to import torch_geometric.utils.from_smiles. "
            "Ensure torch-geometric is installed and compatible with your environment."
        ) from e

    # RDKit is imported inside from_smiles; provide a clearer error if missing
    try:
        # A tiny smoke import; if RDKit missing, from_smiles will error later.
        import rdkit  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Odor preprocessing requires RDKit because it converts SMILES -> molecular graphs. "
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
            # Convert to graph
            d = from_smiles(smiles, with_hydrogen=with_hydrogen, kekulize=kekulize)

            # Labels
            y = [_to_float_or_nan(row.get(c)) for c in task_cols]
            d.y = torch.tensor(y, dtype=torch.float32)
            # Keep original row index as an attribute (helps debugging)
            d.raw_id = int(idx)
            data_list.append(d)

    print(f"[Odor] Loaded {len(data_list)} molecules, tasks={len(task_cols)}, smiles_col='{smiles_col}'.")
    return SimpleListDataset(data_list=data_list, tasks=task_cols, raw_path=str(csv_path))


def load_dataset(name: str, root: str, *, odor_url: str = DEFAULT_ODOR_URL):
    name = name.lower()
    if name in ["tox21", "sider"]:
        from torch_geometric.datasets import MoleculeNet
        return MoleculeNet(root=root, name=name.upper())
    elif name in ["ogbg-molpcba", "molpcba", "pcba"]:
        from ogb.graphproppred import PygGraphPropPredDataset
        return PygGraphPropPredDataset(name="ogbg-molpcba", root=root)
    elif name in ["odor", "openpom-odor", "openpom", "gs-lf", "gs_lf"]:
        return load_odor_dataset(root=root, url=odor_url)
    else:
        raise ValueError(
            f"Unsupported dataset: {name}. Use tox21, sider, ogbg-molpcba, odor."
        )


def get_label_matrix(dataset) -> np.ndarray:
    """Returns y as numpy float array [num_graphs, num_tasks], with NaN for missing."""
    ys = []
    for i in range(len(dataset)):
        y = dataset[i].y
        if y is None:
            raise ValueError(f"Graph {i} has y=None.")
        y = y.view(-1).detach().cpu().numpy()  # [T]
        ys.append(y)
    Y = np.vstack(ys).astype(np.float32)  # [n, T]
    return Y


def select_least_missing_tasks(Y: np.ndarray, N: int) -> Tuple[List[int], np.ndarray]:
    """Select N tasks with least missing labels."""
    missing = np.isnan(Y)  # [n, T]
    missing_rate = missing.mean(axis=0)  # [T]
    order = np.argsort(missing_rate)  # ascending
    selected = order[:N].tolist()
    return selected, missing_rate


def filter_graphs_no_nan_on_tasks(Y: np.ndarray, task_ids: List[int]) -> np.ndarray:
    """Keep graphs where all selected tasks are non-NaN."""
    subY = Y[:, task_ids]  # [n, N]
    keep_mask = ~np.isnan(subY).any(axis=1)
    kept_ids = np.where(keep_mask)[0].astype(np.int64)
    return kept_ids


def filter_zero_edge_graphs(dataset, ids: np.ndarray) -> Tuple[np.ndarray, int]:
    """Drop graphs with zero edges."""
    kept = []
    dropped = 0
    for i in ids:
        d = dataset[int(i)]
        if (not hasattr(d, "edge_index")) or d.edge_index is None or d.edge_index.size(1) == 0:
            dropped += 1
            continue
        kept.append(int(i))
    return np.array(kept, dtype=np.int64), dropped


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else float("nan")


def pairwise_task_association(Y_sel: np.ndarray, task_ids: List[int]) -> dict:
    """Compute pairwise association statistics among selected tasks on a fully-labeled subset."""
    assert Y_sel.ndim == 2
    n, N = Y_sel.shape
    if N < 2:
        return {
            "n_graphs": int(n),
            "n_tasks": int(N),
            "task_ids": [int(t) for t in task_ids],
            "note": "N<2, no pairwise stats.",
        }

    # Robust binarization: treat positive as 1, non-positive as 0 (handles {0,1} and {-1,1})
    Y_bin = (Y_sel > 0).astype(np.int64)

    prev = Y_bin.mean(axis=0)  # P(y=1)
    per_task = []
    for k in range(N):
        per_task.append(
            {
                "task_id": int(task_ids[k]),
                "p1": float(prev[k]),
                "p0": float(1.0 - prev[k]),
                "count1": int(Y_bin[:, k].sum()),
                "count0": int(n - Y_bin[:, k].sum()),
            }
        )

    phi_mat = np.full((N, N), np.nan, dtype=np.float64)
    mi_mat = np.full((N, N), np.nan, dtype=np.float64)
    pairs = []

    def h_binary_natlog(p1: float) -> float:
        """Binary entropy in nats: H(p)= -p log p -(1-p) log(1-p)."""
        p1 = float(p1)
        p0 = 1.0 - p1
        h = 0.0
        if p1 > 0.0:
            h -= p1 * float(np.log(p1))
        if p0 > 0.0:
            h -= p0 * float(np.log(p0))
        return float(h)

    def mi_from_counts(n00, n01, n10, n11):
        total = n00 + n01 + n10 + n11
        if total == 0:
            return float("nan")
        p00, p01, p10, p11 = n00 / total, n01 / total, n10 / total, n11 / total
        px0, px1 = (n00 + n01) / total, (n10 + n11) / total
        py0, py1 = (n00 + n10) / total, (n01 + n11) / total

        mi = 0.0
        for pxy, px, py in [
            (p00, px0, py0),
            (p01, px0, py1),
            (p10, px1, py0),
            (p11, px1, py1),
        ]:
            if pxy > 0 and px > 0 and py > 0:
                mi += pxy * np.log(pxy / (px * py))
        return float(mi)

    for i in range(N):
        phi_mat[i, i] = 1.0
        mi_mat[i, i] = 0.0
        yi = Y_bin[:, i].astype(np.int64)
        for j in range(i + 1, N):
            yj = Y_bin[:, j].astype(np.int64)

            n11 = int(np.sum((yi == 1) & (yj == 1)))
            n10 = int(np.sum((yi == 1) & (yj == 0)))
            n01 = int(np.sum((yi == 0) & (yj == 1)))
            n00 = int(np.sum((yi == 0) & (yj == 0)))

            denom = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
            phi = float((n11 * n00 - n10 * n01) / denom) if denom != 0 else float("nan")
            mi = mi_from_counts(n00, n01, n10, n11)

            # Entropy + normalized mutual information (all in natural log; unit is nats)
            p_yi1 = _safe_div((n10 + n11), n)
            p_yj1 = _safe_div((n01 + n11), n)
            h_yi = h_binary_natlog(p_yi1) if not np.isnan(p_yi1) else float("nan")
            h_yj = h_binary_natlog(p_yj1) if not np.isnan(p_yj1) else float("nan")
            h_min = min(h_yi, h_yj) if (not np.isnan(h_yi) and not np.isnan(h_yj)) else float("nan")
            nmi_min = _safe_div(mi, h_min) if (not np.isnan(mi) and not np.isnan(h_min) and h_min > 0) else float("nan")
            h_sum = h_yi + h_yj if (not np.isnan(h_yi) and not np.isnan(h_yj)) else float("nan")
            nmi_sym = _safe_div(2.0 * mi, h_sum) if (not np.isnan(mi) and not np.isnan(h_sum) and h_sum > 0) else float("nan")

            p_yj1_given_yi1 = _safe_div(n11, (n11 + n10))
            p_yj1_given_yi0 = _safe_div(n01, (n01 + n00))
            p_yi1_given_yj1 = _safe_div(n11, (n11 + n01))
            p_yi1_given_yj0 = _safe_div(n10, (n10 + n00))

            item = {
                "task_i_pos": int(i),
                "task_j_pos": int(j),
                "task_i_id": int(task_ids[i]),
                "task_j_id": int(task_ids[j]),
                "n": int(n),
                "contingency": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
                "phi_mcc": float(phi),
                "mutual_info_natlog": float(mi),
                "h_yi_natlog": float(h_yi),
                "h_yj_natlog": float(h_yj),
                "nmi_min": float(nmi_min),
                "nmi_symmetric": float(nmi_sym),
                "p(yj=1|yi=1)": float(p_yj1_given_yi1),
                "p(yj=1|yi=0)": float(p_yj1_given_yi0),
                "p(yi=1|yj=1)": float(p_yi1_given_yj1),
                "p(yi=1|yj=0)": float(p_yi1_given_yj0),
            }
            pairs.append(item)

            phi_mat[i, j] = phi_mat[j, i] = phi
            mi_mat[i, j] = mi_mat[j, i] = mi

    pairs_sorted = sorted(
        pairs,
        key=lambda d: (abs(d["phi_mcc"]) if not np.isnan(d["phi_mcc"]) else -1),
        reverse=True,
    )

    return {
        "n_graphs": int(n),
        "n_tasks": int(N),
        "task_ids": [int(t) for t in task_ids],
        "per_task": per_task,
        "pairwise_sorted_by_abs_phi": pairs_sorted,
        "phi_matrix": phi_mat.tolist(),
        "mi_matrix": mi_mat.tolist(),
        "mi_note": "mutual_info_natlog uses natural log; unit is nats.",
        "nmi_note": "nmi_min = MI / min(H(yi),H(yj)); nmi_symmetric = 2*MI/(H(yi)+H(yj)); all use natural log (nats).",
        "binarization_note": "Y_bin = (Y_sel > 0).astype(int); supports {0,1} or {-1,1}.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["tox21", "sider", "ogbg-molpcba", "molpcba", "pcba", "odor", "openpom-odor", "openpom", "gs-lf", "gs_lf"],
    )
    ap.add_argument("--root", type=str, default="./data", help="Dataset root dir.")
    ap.add_argument("--topN", type=int, required=True, help="Select N tasks with least missing labels.")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory to save ids/tasks.")
    ap.add_argument("--seed", type=int, default=0)
    # One-step: default enable zero-edge filtering; disable via flag.
    ap.add_argument(
        "--no_filter_no_edge",
        action="store_true",
        help="Disable filtering of zero-edge graphs. (By default, zero-edge graphs are dropped.)",
    )

    # Odor-specific knobs (safe no-ops for other datasets)
    ap.add_argument(
        "--odor_url",
        type=str,
        default=DEFAULT_ODOR_URL,
        help="(Odor only) CSV download URL.",
    )

    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = load_dataset(args.dataset, args.root, odor_url=args.odor_url)
    Y = get_label_matrix(ds)  # [n, T]
    n, T = Y.shape

    if args.topN < 1 or args.topN > T:
        raise ValueError(f"--topN must be in [1, {T}], got {args.topN}")

    selected_tasks, missing_rate = select_least_missing_tasks(Y, args.topN)

    # Step 1: label filtering
    kept_after_label = filter_graphs_no_nan_on_tasks(Y, selected_tasks)
    dropped_label = int(n - len(kept_after_label))

    # Step 2: zero-edge filtering (default ON)
    if args.no_filter_no_edge:
        kept_final = kept_after_label
        dropped_no_edge = 0
    else:
        kept_final, dropped_no_edge = filter_zero_edge_graphs(ds, kept_after_label)

    # Print report
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Total graphs: {n}")
    print(f"Total tasks: {T}")
    print(f"Selected top-{args.topN} tasks (least missing): {selected_tasks}")
    print("Missing rates for selected tasks:")
    for t in selected_tasks:
        print(f"  task {t:>3d}: missing_rate={missing_rate[t]:.6f}")
    print("-" * 80)
    print(
        f"After label filtering (no NaN on selected tasks): {len(kept_after_label)} "
        f"(dropped {dropped_label})"
    )
    if args.no_filter_no_edge:
        print("Zero-edge filtering: DISABLED")
        print(f"Final graphs kept: {len(kept_final)}")
    else:
        print(f"After zero-edge filtering: {len(kept_final)} (dropped {dropped_no_edge})")
    print("=" * 80)

    # ============================
    # Graph size statistics (FINAL)
    # ============================
    total_nodes = 0
    total_edges = 0
    total_undirected_edges = 0  # if edges are stored bi-directionally, this avoids double counting
    max_nodes = 0
    max_edges = 0

    for gid in kept_final:
        d = ds[int(gid)]

        # nodes
        if hasattr(d, "num_nodes") and d.num_nodes is not None:
            n_nodes = int(d.num_nodes)
        elif hasattr(d, "x") and d.x is not None:
            n_nodes = int(d.x.size(0))
        else:
            # fallback: cannot infer
            continue

        # edges (directed count as stored in edge_index)
        if (not hasattr(d, "edge_index")) or d.edge_index is None:
            n_edges = 0
        else:
            n_edges = int(d.edge_index.size(1))

        total_nodes += n_nodes
        total_edges += n_edges
        max_nodes = max(max_nodes, n_nodes)
        max_edges = max(max_edges, n_edges)

        # optional: estimate undirected edges by unique {min(u,v), max(u,v)}
        if hasattr(d, "edge_index") and d.edge_index is not None and d.edge_index.numel() > 0:
            ei = d.edge_index
            u = ei[0].detach().cpu().numpy()
            v = ei[1].detach().cpu().numpy()
            a = np.minimum(u, v)
            b = np.maximum(u, v)
            pairs = np.stack([a, b], axis=1)
            # unique rows
            n_undir = np.unique(pairs, axis=0).shape[0]
            total_undirected_edges += int(n_undir)

    n_final = int(len(kept_final))
    if n_final > 0:
        print("Graph size statistics on FINAL filtered set:")
        print(f"  Avg #nodes: {total_nodes / n_final:.2f}   (max={max_nodes})")
        print(f"  Avg #edges (as stored): {total_edges / n_final:.2f}   (max={max_edges})")
        print(f"  Avg #edges (unique undirected): {total_undirected_edges / n_final:.2f}")
        print("-" * 80)


    # ============================
    # Pairwise association analysis
    # ============================
    assoc = None
    try:
        Y_sel = Y[kept_final][:, selected_tasks]  # [n_final, N]
        if np.isnan(Y_sel).any():
            mask = ~np.isnan(Y_sel).any(axis=1)
            Y_sel = Y_sel[mask]
        assoc = pairwise_task_association(Y_sel, selected_tasks)

        print("Pairwise task association on FINAL filtered set:")
        print(
            f"  n_graphs={assoc.get('n_graphs')}, n_tasks={assoc.get('n_tasks')}, task_ids={assoc.get('task_ids')}"
        )
        print("Per-task prevalence P(y=1):")
        for t in assoc.get("per_task", []):
            print(
                f"  task {t['task_id']:>3d}: P1={t['p1']:.4f}  (count1={t['count1']}, count0={t['count0']})"
            )

        if assoc.get("n_tasks", 0) >= 2:
            print("-" * 80)
            print("Top pairs by |phi/MCC| (showing up to 10):")
            for k, p in enumerate(assoc["pairwise_sorted_by_abs_phi"][:10], start=1):
                c = p["contingency"]
                print(
                    f"[{k:02d}] ({p['task_i_id']},{p['task_j_id']}) "
                    f"phi={p['phi_mcc']:.4f}, MI={p['mutual_info_natlog']:.6f}, "
                    f"NMI(min)={p.get('nmi_min', float('nan')):.6f}, "
                    f"n11={c['n11']}, n10={c['n10']}, n01={c['n01']}, n00={c['n00']}, "
                    f"P(yj=1|yi=1)={p['p(yj=1|yi=1)']:.4f}, P(yj=1|yi=0)={p['p(yj=1|yi=0)']:.4f}"
                )
            print("-" * 80)
    except Exception as e:
        print(f"Warning: failed to compute pairwise task association stats: {e}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional task names for datasets that expose them
    all_task_names: Optional[List[str]] = None
    if hasattr(ds, "tasks") and isinstance(getattr(ds, "tasks"), (list, tuple)):
        all_task_names = list(getattr(ds, "tasks"))

    selected_task_names: Optional[List[str]] = None
    if all_task_names is not None:
        try:
            selected_task_names = [str(all_task_names[i]) for i in selected_tasks]
        except Exception:
            selected_task_names = None

    meta = {
        "dataset": args.dataset,
        "root": os.path.abspath(args.root),
        "topN": int(args.topN),
        "selected_task_ids": [int(x) for x in selected_tasks],
        "num_graphs_before": int(n),
        "num_graphs_after_label_filter": int(len(kept_after_label)),
        "num_graphs_after_zero_edge_filter": int(len(kept_final)),
        "dropped_by_label_filter": int(dropped_label),
        "dropped_by_zero_edge_filter": int(dropped_no_edge),
        "zero_edge_filter_enabled": bool(not args.no_filter_no_edge),
        "seed": int(args.seed),
    }

    if all_task_names is not None:
        meta["task_names"] = all_task_names
    if selected_task_names is not None:
        meta["selected_task_names"] = selected_task_names

    # Odor provenance
    if args.dataset.lower() in {"odor", "openpom-odor", "openpom", "gs-lf", "gs_lf"}:
        meta["odor_url"] = str(args.odor_url)
        if hasattr(ds, "raw_path"):
            meta["odor_raw_path"] = str(getattr(ds, "raw_path"))

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if assoc is not None:
        with open(out_dir / "pairwise_assoc.json", "w", encoding="utf-8") as f:
            json.dump(assoc, f, indent=2, ensure_ascii=False)

    np.save(out_dir / "kept_graph_ids.npy", kept_final)
    np.save(out_dir / "selected_task_ids.npy", np.array(selected_tasks, dtype=np.int64))

    print(f"Saved preprocessing outputs to: {out_dir.resolve()}")
    print("  - meta.json")
    print("  - kept_graph_ids.npy  (already zero-edge filtered)")
    print("  - selected_task_ids.npy")
    if assoc is not None:
        print("  - pairwise_assoc.json")


if __name__ == "__main__":
    main()
