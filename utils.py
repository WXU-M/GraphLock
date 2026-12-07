#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Utility helpers (seeding, metrics, folds, and PyG Data cloning).

This module contains logic extracted from the original monolithic script.
The intent is *pure refactor*: behavior and defaults are preserved.
"""

from __future__ import annotations

import copy
from typing import List, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def roc_auc_safe(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC with a safeguard for degenerate labels."""
    if np.all(y_true == y_true[0]):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def build_folds_stratified(labels: np.ndarray, n_splits: int, seed: int) -> List[np.ndarray]:
    """Build stratified folds. Each element is the test indices for that fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[np.ndarray] = []
    idx_all = np.arange(len(labels))
    for _, test_idx in skf.split(idx_all, labels):
        folds.append(test_idx.astype(np.int64))
    return folds


# -------------------------
# PyG Data helpers (for injection)
# -------------------------

def clone_data(data):
    """Shallow copy + clone tensors we might mutate (x/edge_index/edge_attr/y/inj_y).

    Note: This mirrors the original implementation, and intentionally does not
    deep-copy arbitrary attributes.
    """
    d = copy.copy(data)
    if getattr(d, "x", None) is not None:
        d.x = d.x.clone()
    if getattr(d, "edge_index", None) is not None:
        d.edge_index = d.edge_index.clone()
    if getattr(d, "edge_attr", None) is not None:
        d.edge_attr = d.edge_attr.clone()
    if getattr(d, "y", None) is not None:
        d.y = d.y.clone()
    if getattr(d, "inj_y", None) is not None:
        d.inj_y = d.inj_y.clone()
    return d


def compute_node_max(graphs: Sequence) -> int:
    return max(int(g.num_nodes) for g in graphs)
