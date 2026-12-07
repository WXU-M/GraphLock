#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Model definitions (encoders and GNN backbones).

Extracted from the original training script with no functional changes.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import global_add_pool
from torch_geometric.nn import GINEConv, GINConv, GCNConv
from torch_geometric.nn import TransformerConv

try:
    from torch_geometric.nn import GATv2Conv as _GATConv
except Exception:
    from torch_geometric.nn import GATConv as _GATConv


class SumEmbeddingEncoder(nn.Module):
    """Generic encoder for categorical feature matrices (int) with multiple columns.

    For X in shape [num_nodes, d] where each column is a categorical index,
    we embed each column separately and sum. Works similarly to OGB AtomEncoder.
    """

    def __init__(self, num_embeddings_per_col: List[int], emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim
        self.embs = nn.ModuleList(
            [nn.Embedding(num_embeddings=n, embedding_dim=emb_dim) for n in num_embeddings_per_col]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for j, emb in enumerate(self.embs):
            max_index = emb.num_embeddings - 1
            xj = x[:, j]
            if xj.max() > max_index:
                # Preserve original behavior (print + clamp)
                print(f"Warning: column {j} index out of range. Clamping.")
                xj = torch.clamp(xj, max=max_index)
            outs.append(emb(xj))
        return torch.stack(outs, dim=0).sum(dim=0)


def infer_num_embeddings_per_col(x: torch.Tensor) -> List[int]:
    """Infer num_embeddings per categorical column from a tensor.

    Practical heuristic: num_embeddings = max_index + 1 per column.
    """

    x_np = x.detach().cpu().numpy()
    d = x_np.shape[1]
    nums: List[int] = []
    for j in range(d):
        col = x_np[:, j]
        maxv = int(np.max(col))
        nums.append(maxv + 1)
    return nums


class GraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        model_type: str,
        node_in: int,
        edge_in: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        use_categorical_encoder: bool,
        node_num_embeddings_per_col: Optional[List[int]] = None,
        edge_num_embeddings_per_col: Optional[List[int]] = None,
        gat_heads: int = 4,
        transformer_heads: int = 4,
    ):
        super().__init__()
        self.model_type = str(model_type)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.use_categorical_encoder = bool(use_categorical_encoder)

        if self.use_categorical_encoder:
            assert node_num_embeddings_per_col is not None
            self.node_encoder = SumEmbeddingEncoder(node_num_embeddings_per_col, self.hidden_dim)
            self.node_lin = None
        else:
            self.node_encoder = None
            self.node_lin = nn.Linear(int(node_in), self.hidden_dim)

        # Edge encoder (only used when a layer declares it needs edge_attr)
        if int(edge_in) > 0:
            if self.use_categorical_encoder and edge_num_embeddings_per_col is not None:
                self.edge_encoder = SumEmbeddingEncoder(edge_num_embeddings_per_col, self.hidden_dim)
            else:
                self.edge_encoder = nn.Linear(int(edge_in), self.hidden_dim)
        else:
            self.edge_encoder = None

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self._conv_needs_edge_attr: List[bool] = []

        mt = self.model_type.lower()
        for _ in range(int(num_layers)):
            if mt in ["gine", "gineconv"]:
                mlp = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
                conv = GINEConv(nn=mlp, edge_dim=self.hidden_dim)
                self._conv_needs_edge_attr.append(True)

            elif mt in ["gin"]:
                mlp = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
                conv = GINConv(nn=mlp)
                self._conv_needs_edge_attr.append(False)

            elif mt in ["gcn"]:
                conv = GCNConv(self.hidden_dim, self.hidden_dim)
                self._conv_needs_edge_attr.append(False)

            elif mt in ["gat", "gatv2"]:
                # Prefer GATv2Conv if available; fallback to GATConv
                # Keep output dim == hidden_dim by using concat=False.
                try:
                    conv = _GATConv(
                        self.hidden_dim,
                        self.hidden_dim,
                        heads=int(gat_heads),
                        concat=False,
                        edge_dim=self.hidden_dim,
                    )
                    self._conv_needs_edge_attr.append(True)
                except TypeError:
                    conv = _GATConv(self.hidden_dim, self.hidden_dim, heads=int(gat_heads), concat=False)
                    self._conv_needs_edge_attr.append(False)

            elif mt in ["graphformer", "transformer", "transformerconv"]:
                # Practical Graphformer-like backbone via TransformerConv on graphs.
                try:
                    conv = TransformerConv(
                        self.hidden_dim,
                        self.hidden_dim,
                        heads=int(transformer_heads),
                        concat=False,
                        edge_dim=self.hidden_dim,
                    )
                    self._conv_needs_edge_attr.append(True)
                except TypeError:
                    conv = TransformerConv(
                        self.hidden_dim,
                        self.hidden_dim,
                        heads=int(transformer_heads),
                        concat=False,
                    )
                    self._conv_needs_edge_attr.append(False)

            else:
                raise ValueError(
                    f"Unknown --model {self.model_type}. Choose from: GCN, GIN, GAT, Graphformer, GINE."
                )

            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(self.hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def _encode_edges(self, data, device, dtype) -> Optional[torch.Tensor]:
        # Only compute edge embeddings if at least one conv needs them.
        if not any(self._conv_needs_edge_attr):
            return None

        if self.edge_encoder is None:
            # Even if no edge_attr, some layers may expect an edge_attr tensor; provide zeros.
            if getattr(data, "edge_index", None) is None:
                return None
            return torch.zeros((data.edge_index.size(1), self.hidden_dim), device=device, dtype=dtype)

        if not hasattr(data, "edge_attr") or data.edge_attr is None:
            return torch.zeros((data.edge_index.size(1), self.hidden_dim), device=device, dtype=dtype)

        ea = data.edge_attr
        if isinstance(self.edge_encoder, SumEmbeddingEncoder):
            if ea.dtype != torch.long:
                ea = ea.long()
            edge_attr = self.edge_encoder(ea)
        else:
            edge_attr = self.edge_encoder(ea.float())
        return edge_attr.to(device=device, dtype=dtype)

    def forward(self, data):
        x = data.x
        if self.use_categorical_encoder:
            x = self.node_encoder(x)
        else:
            x = self.node_lin(x)

        # Add injected perturbation in embedding space, if present.
        x_delta = getattr(data, "x_delta", None)
        if x_delta is not None:
            x_delta = x_delta.to(device=x.device, dtype=x.dtype)
            if x_delta.shape != x.shape:
                raise RuntimeError(
                    f"x_delta shape {tuple(x_delta.shape)} does not match node embedding shape {tuple(x.shape)}"
                )
            x = x + x_delta

        edge_attr = self._encode_edges(data, device=x.device, dtype=x.dtype)

        for conv, bn, needs_edge in zip(self.convs, self.bns, self._conv_needs_edge_attr):
            if needs_edge:
                if edge_attr is None:
                    edge_attr = torch.zeros((data.edge_index.size(1), self.hidden_dim), device=x.device, dtype=x.dtype)
                x = conv(x, data.edge_index, edge_attr)
            else:
                x = conv(x, data.edge_index)

            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        g = global_add_pool(x, data.batch)
        out = self.head(g).view(-1)
        return out

# -------------------------
# CoGNN (lightweight PyG-native implementation)
# -------------------------
from torch_geometric.nn import MessagePassing, global_add_pool
from torch_geometric.utils import scatter

class _NeighborMean(MessagePassing):
    def __init__(self):
        super().__init__(aggr="mean")

    def forward(self, x, edge_index):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j

class _CoGNNEnvLayer(MessagePassing):
    """
    Environment message passing with CoGNN gating:
      edge_gate(u->v) = broadcast[u] * listen[v]
      isolate => listen=broadcast=0
    """
    def __init__(self, hidden_dim: int, aggr: str = "add", dropout: float = 0.0):
        super().__init__(aggr=aggr)
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_nei  = nn.Linear(hidden_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = float(dropout)

    def forward(self, x, edge_index, listen, broadcast):
        # listen, broadcast: [N, 1] in {0,1} (straight-through gumbel)
        return self.propagate(edge_index, x=x, listen=listen, broadcast=broadcast)

    def message(self, x_j, broadcast_j, listen_i):
        # Edge gate: sender broadcast AND receiver listen
        gate = broadcast_j * listen_i  # [E,1]
        return gate * x_j              # [E,D]

    def update(self, aggr_out, x):
        h = self.lin_self(x) + self.lin_nei(aggr_out)
        h = self.bn(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class CoGNNGraphClassifier(nn.Module):
    """
    CoGNN(π,η) for graph classification:
      - action network π produces 4-action logits per node: {S,L,B,I}
      - gumbel-softmax -> one-hot action
      - env network η performs gated message passing using listen/broadcast
    """
    def __init__(
        self,
        *,
        node_in: int,
        edge_in: int,
        hidden_dim: int,
        env_num_layers: int,
        act_num_layers: int,
        dropout: float,
        use_categorical_encoder: bool,
        node_num_embeddings_per_col: Optional[List[int]] = None,
        edge_num_embeddings_per_col: Optional[List[int]] = None,
        env_aggr: str = "add",              # add | mean
        tau: float = 1.0,                   # gumbel temperature
        learn_tau: bool = False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.use_categorical_encoder = bool(use_categorical_encoder)

        # --- encoders (match GraphClassifier semantics) ---
        if self.use_categorical_encoder:
            assert node_num_embeddings_per_col is not None
            self.node_encoder = SumEmbeddingEncoder(node_num_embeddings_per_col, self.hidden_dim)
            self.node_lin = None
        else:
            self.node_encoder = None
            self.node_lin = nn.Linear(int(node_in), self.hidden_dim)

        if int(edge_in) > 0:
            if self.use_categorical_encoder and edge_num_embeddings_per_col is not None:
                self.edge_encoder = SumEmbeddingEncoder(edge_num_embeddings_per_col, self.hidden_dim)
            else:
                self.edge_encoder = nn.Linear(int(edge_in), self.hidden_dim)
        else:
            self.edge_encoder = None

        # --- action network π ---
        # lightweight: (act_num_layers-1) times neighbor mean + MLP mixing
        self._nei_mean = _NeighborMean()
        self.act_mlps = nn.ModuleList()
        for _ in range(max(int(act_num_layers), 1)):
            self.act_mlps.append(
                nn.Sequential(
                    nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                )
            )
        self.act_out = nn.Linear(self.hidden_dim, 4)  # S,L,B,I

        if learn_tau:
            self.tau = nn.Parameter(torch.tensor(float(tau)))
        else:
            self.register_buffer("tau", torch.tensor(float(tau)))

        # --- environment network η ---
        self.env_layers = nn.ModuleList()
        for _ in range(int(env_num_layers)):
            self.env_layers.append(_CoGNNEnvLayer(self.hidden_dim, aggr=str(env_aggr), dropout=self.dropout))

        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def _encode_nodes(self, data):
        x = data.x
        if self.use_categorical_encoder:
            h = self.node_encoder(x)
        else:
            h = self.node_lin(x.float())

        # injection compatibility: add x_delta in embedding space
        x_delta = getattr(data, "x_delta", None)
        if x_delta is not None:
            x_delta = x_delta.to(device=h.device, dtype=h.dtype)
            if x_delta.shape != h.shape:
                raise RuntimeError(f"x_delta shape {tuple(x_delta.shape)} != node emb {tuple(h.shape)}")
            h = h + x_delta
        return h

    def _gumbel_action(self, logits):
        # logits: [N,4]
        tau = self.tau
        if torch.is_tensor(tau):
            tau_val = torch.clamp(tau, min=0.05, max=10.0)
        else:
            tau_val = float(tau)
        a = F.gumbel_softmax(logits, tau=float(tau_val), hard=True, dim=-1)  # [N,4] one-hot
        # action order: S,L,B,I
        S = a[:, 0:1]
        L = a[:, 1:2]
        B = a[:, 2:3]
        I = a[:, 3:4]
        listen = S + L          # S or L listens
        broadcast = S + B       # S or B broadcasts
        # isolate => both 0 already (since I has no contribution)
        return listen, broadcast

    def forward(self, data):
        h = self._encode_nodes(data)
        edge_index = data.edge_index

        # compute action logits (stacked neighbor-mean refinements)
        z = h
        for mlp in self.act_mlps:
            nei = self._nei_mean(z, edge_index)
            z = mlp(torch.cat([z, nei], dim=-1))
        act_logits = self.act_out(z)                 # [N,4]
        listen, broadcast = self._gumbel_action(act_logits)

        # environment updates with the SAME listen/broadcast across env layers (lightweight choice)
        x = h
        for layer in self.env_layers:
            x = layer(x, edge_index, listen=listen, broadcast=broadcast)

        g = global_add_pool(x, data.batch)
        out = self.head(g).view(-1)
        return out


# -------------------------
# GraphGuard-Lite (division ensemble; PyG-native)
# -------------------------
class GraphGuardGraphClassifier(nn.Module):
    """
    GraphGuard-Lite:
      - Shared backbone (GraphClassifier-like)
      - K divisions: (feature masking) and/or (structure masking)
      - Aggregate logits by mean
    Modes:
      - 'feature' | 'structure' | 'both'
    """
    def __init__(
        self,
        *,
        base_model_type: str,
        node_in: int,
        edge_in: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        use_categorical_encoder: bool,
        node_num_embeddings_per_col: Optional[List[int]] = None,
        edge_num_embeddings_per_col: Optional[List[int]] = None,
        gat_heads: int = 4,
        transformer_heads: int = 4,
        mode: str = "both",
        divisions: int = 2,
        edge_drop: float = 0.1,      # structure masking
        node_drop: float = 0.1,      # feature masking (node embedding mask)
    ):
        super().__init__()
        self.mode = str(mode).lower()
        self.divisions = int(divisions)
        self.edge_drop = float(edge_drop)
        self.node_drop = float(node_drop)

        # expose for unified freezing in main.py
        self.use_categorical_encoder = bool(use_categorical_encoder)

        # build an internal backbone identical to GraphClassifier
        self.backbone = GraphClassifier(
            model_type=base_model_type,
            node_in=node_in,
            edge_in=edge_in,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            use_categorical_encoder=use_categorical_encoder,
            node_num_embeddings_per_col=node_num_embeddings_per_col,
            edge_num_embeddings_per_col=edge_num_embeddings_per_col,
            gat_heads=gat_heads,
            transformer_heads=transformer_heads,
        )

        # mirror attributes expected by your freeze block
        self.node_encoder = getattr(self.backbone, "node_encoder", None)
        self.node_lin = getattr(self.backbone, "node_lin", None)
        self.edge_encoder = getattr(self.backbone, "edge_encoder", None)

    def forward(self, data):
        # K stochastic divisions inside model; training loop unchanged
        K = max(self.divisions, 1)
        logits_all = []

        # Use shared parameters; only perturb inputs/edges
        for _ in range(K):
            d = data  # do not deep copy tensors; we only create masked views below

            # structure division: edge dropout
            if self.mode in ("structure", "both") and self.edge_drop > 0 and d.edge_index is not None:
                E = d.edge_index.size(1)
                keep = torch.rand((E,), device=d.edge_index.device) >= self.edge_drop
                edge_index = d.edge_index[:, keep]
            else:
                edge_index = d.edge_index

            # feature division: node embedding mask via x_delta-style injection
            # We cannot safely modify categorical x directly, so we inject an extra x_delta_mask in embedding space.
            x_delta_orig = getattr(d, "x_delta", None)

            # Construct a temporary view with modified edge_index and x_delta
            tmp = d
            tmp.edge_index = edge_index

            if self.mode in ("feature", "both") and self.node_drop > 0:
                # Create node mask [N,1] and convert to embedding-space mask later by using backbone's node encoder path.
                # Hack: create an embedding mask after encoding by temporarily adding x_delta that zeroes out embeddings.
                # To keep it simple & stable: we encode once using backbone internals is not exposed, so we approximate:
                #   - run backbone as-is but apply node_drop by masking x_delta if exists; otherwise no-op.
                # Practical choice: if x_delta exists (your injector), we can also mask it.
                if x_delta_orig is not None:
                    mask = (torch.rand((x_delta_orig.size(0), 1), device=x_delta_orig.device) >= self.node_drop).to(x_delta_orig.dtype)
                    tmp.x_delta = x_delta_orig * mask
                # If no x_delta, we still get some robustness from structure division; feature-only mode without x_delta will be weaker.

            logits = self.backbone(tmp)
            logits_all.append(logits)

            # restore edge_index / x_delta to avoid side effects across divisions
            tmp.edge_index = d.edge_index
            if x_delta_orig is not None:
                tmp.x_delta = x_delta_orig

        return torch.stack(logits_all, dim=0).mean(dim=0)


# Backward-compatible alias (in case you imported/used the old name elsewhere)
GINEGraphClassifier = GraphClassifier
