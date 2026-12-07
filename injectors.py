#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Perturbation injection logic.

This file contains the injector classes extracted from the original script.
The implementation is unchanged except for import paths.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from utils import clone_data


class BaseInjector:
    def __init__(self):
        self.is_fitted = False

    def fit(self, graphs: Sequence, *, node_max: int, feat_dim: int, num_classes: int, seed: int):
        self.is_fitted = True
        return self

    def transform(self, data):
        if not self.is_fitted:
            raise RuntimeError("Injector must be fit() before transform().")
        return data


class NoOpInjector(BaseInjector):
    def fit(self, graphs: Sequence, *, node_max: int, feat_dim: int, num_classes: int, seed: int):
        self.is_fitted = True
        return self

    def transform(self, data):
        return data


class YourResearchInjector(BaseInjector):
    """Class-conditional synthetic perturbation injector for node features (continuous; no binarization).

    - fit(): generate a *pool* of perturbation samples for each class, using sklearn.make_classification
            (one sample per graph in that class), then expand to [node_max, feat_dim] with node-wise jitter,
            and project each sample into an L2 ball derived from eps/255 (optionally clip to L∞).
    - transform(): pick the next sample from the class pool (cycling), crop to n nodes, and add to x.

    Label source for choosing class:
      - data.inj_y if present, else data.y
    """

    def __init__(self, *, eps: float = 8.0, enforce_linf: bool = True, proto_scale: float = 3.0):
        super().__init__()
        self.eps = float(eps)
        self.enforce_linf = bool(enforce_linf)
        self.proto_scale = float(proto_scale)

        self.rng = None
        self.node_max = None
        self.feat_dim = None
        self.num_classes = None

        self.delta_pool_by_class = None  # List[np.ndarray], pool per class: [k_c, node_max, feat_dim]
        self._pool_cursor = None

    @staticmethod
    def _l2_rescale_to_limit(arr: np.ndarray, l2_limit: float, eps: float = 1e-12) -> np.ndarray:
        flat = arr.reshape(-1)
        norm = np.linalg.norm(flat, ord=2)
        if norm <= l2_limit:
            return arr
        scale = l2_limit / max(norm, eps)
        return arr * scale

    @staticmethod
    def _smooth_delta_once(delta: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Smooth perturbation delta once using graph adjacency (edge_index).

        - delta: [n, d]
        - edge_index: [2, E], interpreted as src -> dst (PyG convention)

        We compute a simple mean aggregator with implicit self-loop:
            out[dst] = (delta[dst] + sum_{src->dst} delta[src]) / (1 + indeg(dst))

        Notes:
          - Indices outside [0, n) are ignored.
          - This smooths ONLY delta (not x+delta).
        """
        n, d = delta.shape
        if edge_index is None or edge_index.numel() == 0 or n <= 1:
            return delta

        src, dst = edge_index[0], edge_index[1]

        # Keep only edges within [0, n)
        mask = (src >= 0) & (src < n) & (dst >= 0) & (dst < n)
        src = src[mask]
        dst = dst[mask]
        if src.numel() == 0:
            return delta

        # Start with self-loop contribution
        agg = delta.clone()
        deg = torch.ones((n,), device=delta.device, dtype=delta.dtype)

        # Aggregate from src into dst
        agg.index_add_(0, dst, delta.index_select(0, src))
        deg.index_add_(0, dst, torch.ones((dst.numel(),), device=delta.device, dtype=delta.dtype))

        return agg / deg.unsqueeze(1)

    def fit(self, graphs: Sequence, *, node_max: int, feat_dim: int, num_classes: int, seed: int):
        self.rng = np.random.default_rng(int(seed))
        self.node_max = int(node_max)
        self.feat_dim = int(feat_dim)
        self.num_classes = int(num_classes)

        # Count graphs per injection class
        class_counts = [0 for _ in range(self.num_classes)]
        for g in graphs:
            y_val = getattr(g, "inj_y", None)
            if y_val is None:
                y_val = getattr(g, "y", None)
            if y_val is None:
                y_int = 0
            else:
                if torch.is_tensor(y_val):
                    y_int = int(y_val.view(-1)[0].item())
                else:
                    y_int = int(y_val)
            c = y_int % self.num_classes
            class_counts[c] += 1

        total_needed = int(sum(class_counts))

        linf = self.eps / 255.0
        D = self.node_max * self.feat_dim
        l2_limit = linf * float(np.sqrt(D))

        # Weights to approximately match class ratios (important when imbalanced)
        weights = None
        if total_needed > 0:
            w = np.array(class_counts, dtype=np.float64)
            if w.sum() > 0:
                weights = (w / w.sum()).tolist()

        # Separation control (align with cifar_train.py spirit)
        class_sep = float(self.proto_scale) * (10.0 / 3.0)

        # Generate per-sample vectors in R^{feat_dim}
        try:
            from sklearn.datasets import make_classification  # type: ignore

            simple_data, simple_label = make_classification(
                n_samples=max(total_needed, 1),
                n_features=self.feat_dim,
                n_classes=self.num_classes,
                n_informative=self.feat_dim,
                n_redundant=0,
                n_repeated=0,
                n_clusters_per_class=1,
                class_sep=class_sep,
                flip_y=0.0,
                weights=weights,
                random_state=int(seed),
            )
            simple_data = simple_data.astype(np.float32, copy=False)
            simple_label = simple_label.astype(np.int64, copy=False)
        except Exception:
            # Fallback if sklearn unavailable
            simple_data = []
            simple_label = []
            for c in range(self.num_classes):
                for _ in range(class_counts[c]):
                    v = self.rng.standard_normal((self.feat_dim,)).astype(np.float32) * class_sep
                    simple_data.append(v)
                    simple_label.append(c)
            if len(simple_data) == 0:
                simple_data = np.zeros((1, self.feat_dim), dtype=np.float32)
                simple_label = np.zeros((1,), dtype=np.int64)
            else:
                simple_data = np.stack(simple_data, axis=0).astype(np.float32, copy=False)
                simple_label = np.array(simple_label, dtype=np.int64)

        # Bucket vectors by class; top-up if mismatch
        by_class_vecs = [[] for _ in range(self.num_classes)]
        for v, c in zip(simple_data, simple_label):
            by_class_vecs[int(c) % self.num_classes].append(v)

        for c in range(self.num_classes):
            need = class_counts[c]
            have = len(by_class_vecs[c])
            if have >= need:
                continue
            if have > 0:
                mu = np.mean(np.stack(by_class_vecs[c], axis=0), axis=0).astype(np.float32)
            else:
                mu = np.zeros((self.feat_dim,), dtype=np.float32)
            missing = need - have
            extra = (mu[None, :] + self.rng.standard_normal((missing, self.feat_dim)).astype(np.float32)).astype(
                np.float32
            )
            by_class_vecs[c].extend([extra[i] for i in range(missing)])

        # Build per-class pools
        delta_pool = []
        for c in range(self.num_classes):
            k = class_counts[c]
            pool_c = np.zeros((k, self.node_max, self.feat_dim), dtype=np.float32)
            for j in range(k):
                vec = by_class_vecs[c][j].astype(np.float32, copy=False)
                base = np.broadcast_to(vec, (self.node_max, self.feat_dim)).copy()
                jitter = self.rng.standard_normal((self.node_max, self.feat_dim)).astype(np.float32)
                base = base + 0.25 * jitter

                base = self._l2_rescale_to_limit(base, l2_limit)
                if self.enforce_linf:
                    base = np.clip(base, -linf, +linf)

                pool_c[j] = base
            delta_pool.append(pool_c)

        self.delta_pool_by_class = delta_pool
        self._pool_cursor = [0 for _ in range(self.num_classes)]
        self.is_fitted = True
        return self

    def transform(self, data):
        if not self.is_fitted:
            raise RuntimeError("YourResearchInjector.transform() called before fit().")

        if isinstance(data, (list, tuple)):
            return [self.transform(d) for d in data]

        data = clone_data(data)
        x = getattr(data, "x", None)
        if x is None:
            raise RuntimeError("YourResearchInjector requires data.x (node features).")

        n = int(data.num_nodes)
        if n <= 0:
            return data

        n_inject = min(n, self.node_max)

        y_val = getattr(data, "inj_y", None)
        if y_val is None:
            y_val = getattr(data, "y", None)
        if y_val is None:
            y_int = 0
        else:
            if torch.is_tensor(y_val):
                y_int = int(y_val.view(-1)[0].item())
            else:
                y_int = int(y_val)
        c = y_int % self.num_classes

        pool_c = self.delta_pool_by_class[c]
        if pool_c is None or pool_c.shape[0] == 0:
            return data
        j = int(self._pool_cursor[c]) % int(pool_c.shape[0])
        self._pool_cursor[c] = int(self._pool_cursor[c]) + 1

        delta_np = pool_c[j, :n_inject, :]  # [n_inject, feat_dim]
        delta_t = torch.from_numpy(delta_np).to(device=x.device, dtype=torch.float32)

        d_add = int(self.feat_dim)

        # Optional smoothing on DELTA using graph structure (default enabled when edge_index exists)
        delta_use = delta_t[:, :d_add]  # [n_inject, d_add]

        edge_index = getattr(data, "edge_index", None)
        if edge_index is not None and edge_index.numel() > 0:
            edge_index = edge_index.to(device=x.device)
            delta_use = self._smooth_delta_once(delta_use, edge_index)

        # Store perturbation separately (do NOT modify categorical x directly).
        # The model will add this to the node embeddings (hidden space).
        delta_full = torch.zeros((n, d_add), device=x.device, dtype=delta_use.dtype)
        delta_full[:n_inject, :d_add] = delta_use
        data.x_delta = delta_full
        return data
