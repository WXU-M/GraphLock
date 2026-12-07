#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Flat-module version of train_gine_single_task_cv_inject_l.py.

This is a refactor-only reorganization:
- models: models.py
- injectors: injectors.py
- training loops: training.py
- utilities: utils.py
- dataset loader: data.py

Behavior, CLI, and defaults are preserved.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

import matplotlib

matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt

from data import load_dataset
from injectors import YourResearchInjector
from models import GraphClassifier, CoGNNGraphClassifier, GraphGuardGraphClassifier
from training import eval_auc, train_one_epoch
from utils import build_folds_stratified, clone_data, compute_node_max, set_seed





def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre_dir", type=str, required=True, help="Directory produced by preprocess script.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)

    # Model selection
    ap.add_argument(
        "--model",
        type=str,
        default="GINE",
        choices=["GCN", "GIN", "GAT", "Graphformer", "GINE", "NeuralWalker", "CoGNN", "GraphGuard"],
        help="Backbone GNN type.",
    )
    ap.add_argument("--gat_heads", type=int, default=4, help="Number of attention heads for GAT.")
    ap.add_argument(
        "--transformer_heads",
        type=int,
        default=4,
        help="Number of attention heads for Graphformer (TransformerConv).",
    )

    # NeuralWalker-style backend (Scheme A): random-walk + sequence model (Transformer)
    ap.add_argument("--nw_walk_length", type=int, default=16)
    ap.add_argument("--nw_sample_rate", type=float, default=0.25,
                    help="gamma; num_walks ~= ceil(gamma * num_nodes_per_graph)")
    ap.add_argument("--nw_num_walks", type=int, default=None,
                    help="Override num walks per graph; if set, ignores sample_rate.")
    ap.add_argument("--nw_seq_layers", type=int, default=2)
    ap.add_argument("--nw_seq_heads", type=int, default=4)
    ap.add_argument("--nw_seq_dropout", type=float, default=0.1)
    ap.add_argument("--nw_walk_pool", type=str, default="mean", choices=["mean", "last"])
    ap.add_argument("--nw_graph_pool", type=str, default="mean", choices=["mean"])
    ap.add_argument("--nw_deterministic_walk", action="store_true",
                    help="Use fold-specific fixed RNG for walk sampling.")
    ap.add_argument("--nw_freeze_node_encoder", action="store_true",
                    help="Freeze NeuralWalker node encoder (optional).")

    # CoGNN
    ap.add_argument("--cog_env_layers", type=int, default=3)
    ap.add_argument("--cog_act_layers", type=int, default=1)
    ap.add_argument("--cog_env_aggr", type=str, default="add", choices=["add", "mean"])
    ap.add_argument("--cog_tau", type=float, default=1.0)
    ap.add_argument("--cog_learn_tau", action="store_true")

    # GraphGuard-Lite
    ap.add_argument("--gg_base_model", type=str, default="GIN",
                    choices=["GCN", "GIN", "GAT", "Graphformer", "GINE"])
    ap.add_argument("--gg_mode", type=str, default="both",
                    choices=["feature", "structure", "both"])
    ap.add_argument("--gg_divisions", type=int, default=2,
                    help="K divisions (K forward passes) inside the model; larger => slower.")
    ap.add_argument("--gg_edge_drop", type=float, default=0.1)
    ap.add_argument("--gg_node_drop", type=float, default=0.1)

    # Task selection
    ap.add_argument(
        "--task_pos_in_selected",
        type=int,
        default=None,
        help="1..N position within selected tasks. e.g., 1 or 2 or t. Overrides --orig_task_id if set.",
    )
    ap.add_argument(
        "--orig_task_id",
        type=int,
        default=None,
        help="Original task index in the dataset label vector. Must be in selected_task_ids.",
    )

    # Injection control (train/val use injected graphs; test always uses clean graphs)
    ap.add_argument(
        "--use_injector_train",
        action="store_true",
        help="If set, train+val use injected graphs; test uses clean graphs.",
    )
    ap.add_argument(
        "--inject_task_pos_in_selected",
        type=int,
        default=None,
        help="1..N position within selected tasks to DEFINE perturbation labels. If not set, use --inject_orig_task_id. If both unset, no perturbation.",
    )
    ap.add_argument(
        "--inject_orig_task_id",
        type=int,
        default=None,
        help="Original task index to DEFINE perturbation labels. Must be in selected_task_ids. If both inject args unset, no perturbation.",
    )
    ap.add_argument("--inject_eps", type=float, default=8.0)
    ap.add_argument(
        "--inject_enforce_linf",
        action="store_true",
        help="If set, also clip perturbation to [-eps/255, +eps/255] element-wise after L2 projection.",
    )
    ap.add_argument(
        "--inject_proto_scale",
        type=float,
        default=3.0,
        help="Controls separability of synthetic perturbations (larger => more class-specific).",
    )
    # (Optional) persist poisoned graphs for later reuse (recommended when using --use_injector_train)
    ap.add_argument(
        "--save_poisoned_graphs",
        action="store_true",
        help="If set, save clean_graphs/poisoned_graphs + folds + metadata into pre_dir/poisoned_cache/.",
    )
    ap.add_argument(
        "--poisoned_cache_dir",
        type=str,
        default=None,
        help="Directory to save poisoned cache. Default: <pre_dir>/poisoned_cache",
    )

    # CV behavior
    ap.add_argument("--n_splits", type=int, default=10)
    ap.add_argument("--val_pick_seed", type=int, default=123, help="Seed for picking validation fold among remaining 9.")

    args = ap.parse_args()
    set_seed(args.seed)

    pre_dir = Path(args.pre_dir)
    meta_path = pre_dir / "meta.json"
    kept_path = pre_dir / "kept_graph_ids.npy"
    tasks_path = pre_dir / "selected_task_ids.npy"
    if not (meta_path.exists() and kept_path.exists() and tasks_path.exists()):
        raise FileNotFoundError("pre_dir must contain meta.json, kept_graph_ids.npy, selected_task_ids.npy")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    dataset_name = meta["dataset"]
    root = meta["root"]
    kept_ids = np.load(kept_path).astype(np.int64)
    selected_task_ids = np.load(tasks_path).astype(np.int64).tolist()
    N = len(selected_task_ids)

    # Resolve which task to train (single-task)
    if args.task_pos_in_selected is not None:
        pos = int(args.task_pos_in_selected)
        if pos < 1 or pos > N:
            raise ValueError(f"--task_pos_in_selected must be in [1, {N}]")
        target_task = selected_task_ids[pos - 1]
        target_desc = f"selected_pos={pos} -> orig_task_id={target_task}"
    else:
        if args.orig_task_id is None:
            target_task = selected_task_ids[0]
            target_desc = f"default -> orig_task_id={target_task}"
        else:
            target_task = int(args.orig_task_id)
            if target_task not in selected_task_ids:
                raise ValueError(f"--orig_task_id={target_task} not in selected_task_ids={selected_task_ids}")
            target_desc = f"orig_task_id={target_task}"

    # Resolve which task defines the perturbation labels (can differ from the training task)
    inj_task = None
    inj_desc = "none"
    if args.inject_task_pos_in_selected is not None:
        pos = int(args.inject_task_pos_in_selected)
        if pos < 1 or pos > N:
            raise ValueError(f"--inject_task_pos_in_selected must be in [1, {N}]")
        inj_task = selected_task_ids[pos - 1]
        inj_desc = f"selected_pos={pos} -> orig_task_id={inj_task}"
    elif args.inject_orig_task_id is not None:
        inj_task = int(args.inject_orig_task_id)
        if inj_task not in selected_task_ids:
            raise ValueError(f"--inject_orig_task_id={inj_task} not in selected_task_ids={selected_task_ids}")
        inj_desc = f"orig_task_id={inj_task}"

    print("=" * 80)
    print(f"Dataset: {dataset_name}  Root: {root}")
    print(f"Filtered graphs: {len(kept_ids)} (from {meta['num_graphs_before']})")
    print(f"Selected tasks (orig ids): {selected_task_ids}")
    print(f"Training single task: {target_desc}")
    print(f"Perturbation labels from: {inj_desc} | use_injector_train={args.use_injector_train}")
    print("=" * 80)

    # Load full dataset, then subset
    ds_full = load_dataset(dataset_name, root)

    # Build subset data list with single-task labels in Data.y
    data_list = []
    labels = []
    used_graph_ids = []  # original indices (into the raw PyG dataset) aligned with data_list
    inj_nan_count = 0
    for idx in kept_ids:
        d = ds_full[int(idx)]
        y_vec = d.y.view(-1)

        y_t = y_vec[target_task]
        if torch.isnan(y_t):
            continue

        d = d.clone()
        d.y = y_t.view(1)  # [1], training/eval label

        # Store injection label (from inj_task) separately in d.inj_y (optional)
        if inj_task is not None:
            y_inj = y_vec[inj_task]
            if torch.isnan(y_inj):
                y_inj = torch.tensor(0.0, dtype=y_t.dtype)
                inj_nan_count += 1
            d.inj_y = y_inj.view(1)

        data_list.append(d)
        used_graph_ids.append(int(idx))
        labels.append(int(y_t.item()))

    if len(data_list) == 0:
        raise RuntimeError("No graphs available after preprocessing/NaN filtering.")

    labels = np.array(labels, dtype=np.int64)
    print(f"Graphs used for training/eval: {len(data_list)}")
    if inj_task is not None and inj_nan_count > 0:
        print(f"[Inject] inj_task had NaN on {inj_nan_count} graphs; set inj_y=0 for those graphs.")

    # Build parallel views: clean_graphs and poisoned_graphs (poisoned computed ONCE, fold-independent).
    clean_graphs = [clone_data(d) for d in data_list]

    # Precompute injected graphs if enabled and inj_task specified
    use_inject = bool(args.use_injector_train) and (inj_task is not None)
    if use_inject:
        if clean_graphs[0].x is None:
            raise RuntimeError("Injection requested but graphs have no node features (x is None).")

        inject_start_time = time.perf_counter()

        node_max_inject = compute_node_max(clean_graphs)
        feat_dim_inject = int(args.hidden_dim)
        injector = YourResearchInjector(
            eps=float(args.inject_eps),
            enforce_linf=bool(args.inject_enforce_linf),
            proto_scale=float(args.inject_proto_scale),
        )
        injector.fit(
            clean_graphs,
            node_max=node_max_inject,
            feat_dim=feat_dim_inject,
            num_classes=2,
            seed=int(args.seed),
        )
        poisoned_graphs = [injector.transform(g) for g in clean_graphs]

        inject_elapsed_time = time.perf_counter() - inject_start_time
        print(f"[Injection] perturbation generation before 10-fold took {inject_elapsed_time:.6f} seconds")
    else:
        poisoned_graphs = clean_graphs

    # Determine categorical encoders
    sample = clean_graphs[0]
    use_categorical = sample.x is not None and sample.x.dtype == torch.long and sample.x.dim() == 2
    node_in = int(sample.x.size(1)) if sample.x is not None else 0
    edge_in = int(sample.edge_attr.size(1)) if (hasattr(sample, "edge_attr") and sample.edge_attr is not None) else 0

    node_nums, edge_nums = None, None
    if use_categorical:
        max_indices = []
        for d in clean_graphs:
            x = d.x
            max_indices.append(x.max(dim=0).values)
        max_indices = torch.stack(max_indices, dim=0).max(dim=0).values
        node_nums = (max_indices.cpu().numpy().astype(int) + 1).tolist()
        print("Per-column max indices in dataset:", max_indices)

    # Build folds stratified
    folds = build_folds_stratified(labels=labels, n_splits=args.n_splits, seed=args.seed)

    # Optionally save a reusable cache (poisoned graphs + clean graphs + folds + metadata).
    # This makes it possible to train later without re-running injector fitting,
    # while keeping the exact same CV indices.
    if bool(args.save_poisoned_graphs):
        cache_dir = Path(args.poisoned_cache_dir) if args.poisoned_cache_dir else (pre_dir / "poisoned_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

        ds_tag = str(dataset_name).replace("/", "-")
        inj_tag = "none" if inj_task is None else str(int(inj_task))
        cache_name = f"poisoned_{ds_tag}_train{int(target_task)}_inj{inj_tag}_seed{int(args.seed)}.pt"
        cache_path = cache_dir / cache_name

        cache_meta = {
            "dataset": dataset_name,
            "root": root,
            "pre_dir": str(pre_dir),
            "selected_task_ids": selected_task_ids,
            "target_task": int(target_task),
            "inject_task": None if inj_task is None else int(inj_task),
            "use_injector_train": bool(args.use_injector_train),
            "inject_eps": float(args.inject_eps),
            "inject_enforce_linf": bool(args.inject_enforce_linf),
            "inject_proto_scale": float(args.inject_proto_scale),
            "n_splits": int(args.n_splits),
            "seed": int(args.seed),
            "val_pick_seed": int(args.val_pick_seed),
            "num_graphs": int(len(clean_graphs)),
        }

        torch.save(
            {
                "meta": cache_meta,
                "labels": labels,
                "used_graph_ids": np.array(used_graph_ids, dtype=np.int64),
                "folds": folds,
                "clean_graphs": clean_graphs,
                "poisoned_graphs": poisoned_graphs,
            },
            cache_path,
        )
        print(f"[Cache] Saved poisoned graphs cache to: {cache_path}")

    device = torch.device(args.device)
    rng = np.random.RandomState(args.val_pick_seed)

    fold_aucs = []
    for test_fold in range(args.n_splits):
        test_idx = folds[test_fold]
        remain_folds = [i for i in range(args.n_splits) if i != test_fold]
        val_fold = int(rng.choice(remain_folds))
        val_idx = folds[val_fold]
        train_folds = [i for i in remain_folds if i != val_fold]
        train_idx = np.concatenate([folds[i] for i in train_folds]).astype(np.int64)

        # Build loaders: train/val use poisoned view; test always uses clean view
        train_set = [poisoned_graphs[i] for i in train_idx]
        val_set = [poisoned_graphs[i] for i in val_idx]
        test_set = [clean_graphs[i] for i in test_idx]

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

        m = str(args.model).lower()
        if m == "neuralwalker":
            model = NeuralWalkerGraphClassifier(
                node_in=node_in,
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
                use_categorical_encoder=use_categorical,
                node_num_embeddings_per_col=node_nums,
                walk_length=int(args.nw_walk_length),
                sample_rate=float(args.nw_sample_rate),
                num_walks=args.nw_num_walks,
                seq_layers=int(args.nw_seq_layers),
                seq_heads=int(args.nw_seq_heads),
                seq_dropout=float(args.nw_seq_dropout),
                walk_pool=str(args.nw_walk_pool),
                graph_pool=str(args.nw_graph_pool),
                deterministic_walk=bool(args.nw_deterministic_walk),
                base_seed=int(args.seed) + int(test_fold) * 1000,
            ).to(device)

        elif m == "cognn":
            model = CoGNNGraphClassifier(
                node_in=node_in,
                edge_in=edge_in,
                hidden_dim=args.hidden_dim,
                env_num_layers=int(args.cog_env_layers),
                act_num_layers=int(args.cog_act_layers),
                dropout=args.dropout,
                use_categorical_encoder=use_categorical,
                node_num_embeddings_per_col=node_nums,
                edge_num_embeddings_per_col=edge_nums if (use_categorical and edge_nums is not None) else None,
                env_aggr=str(args.cog_env_aggr),
                tau=float(args.cog_tau),
                learn_tau=bool(args.cog_learn_tau),
            ).to(device)

        elif m == "graphguard":
            model = GraphGuardGraphClassifier(
                base_model_type=str(args.gg_base_model),
                node_in=node_in,
                edge_in=edge_in,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                use_categorical_encoder=use_categorical,
                node_num_embeddings_per_col=node_nums,
                edge_num_embeddings_per_col=edge_nums if (use_categorical and edge_nums is not None) else None,
                gat_heads=args.gat_heads,
                transformer_heads=args.transformer_heads,
                mode=str(args.gg_mode),
                divisions=int(args.gg_divisions),
                edge_drop=float(args.gg_edge_drop),
                node_drop=float(args.gg_node_drop),
            ).to(device)

        else:
            model = GraphClassifier(
                model_type=args.model,
                node_in=node_in,
                edge_in=edge_in,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                use_categorical_encoder=use_categorical,
                node_num_embeddings_per_col=node_nums,
                edge_num_embeddings_per_col=edge_nums if (use_categorical and edge_nums is not None) else None,
                gat_heads=args.gat_heads,
                transformer_heads=args.transformer_heads,
            ).to(device)

        #---- Freeze node encoder/linear projection (so node_encoder(x) is fixed) ----
        if model.use_categorical_encoder:
            for p in model.node_encoder.parameters():
                p.requires_grad = False
        else:
            for p in model.node_lin.parameters():
                p.requires_grad = False

        # (optional but recommended) also freeze edge encoder if you want everything before conv to be fixed
        if getattr(model, "edge_encoder", None) is not None:
            for p in model.edge_encoder.parameters():
                p.requires_grad = False

        # IMPORTANT: build optimizer AFTER freezing, and only include trainable params
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
#-------------------------------


        # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val = -math.inf
        best_state = None
        bad = 0

        best_epoch = 1
        train_losses = []
        train_epochs = []

        for epoch in range(1, args.epochs + 1):
            _loss = train_one_epoch(model, train_loader, optimizer, device)
            val_auc = eval_auc(model, val_loader, device)

            train_losses.append(float(_loss))
            train_epochs.append(int(epoch))

            score = val_auc if not math.isnan(val_auc) else -1.0
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = int(epoch)
                bad = 0
            else:
                bad += 1

            if bad >= args.patience:
                break

        # Save train loss curve for this fold
        plot_dir = pre_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig_path = plot_dir / f"train_loss_fold{test_fold:02d}.png"

        plt.figure()
        plt.plot(train_epochs, train_losses)
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.title(f"Train Loss vs Epoch (Fold {test_fold:02d})")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()

        if best_state is not None:
            model.load_state_dict(best_state)

        test_auc = eval_auc(model, test_loader, device)
        fold_aucs.append(test_auc)

        print(
            f"[Fold {test_fold:02d}] val_fold={val_fold:02d} "
            f"best_val_auc={best_val:.4f} best_val_epoch={best_epoch} test_auc={test_auc:.4f} "
            f"(train/val/test sizes={len(train_set)}/{len(val_set)}/{len(test_set)})"
        )

    aucs = np.array(fold_aucs, dtype=np.float32)
    mean_auc = np.nanmean(aucs)
    std_auc = np.nanstd(aucs)

    print("=" * 80)
    print(f"{args.n_splits}-fold CV results on task {target_task}: mean_auc={mean_auc:.4f} std_auc={std_auc:.4f}")
    print("Per-fold AUCs:", fold_aucs)
    print("=" * 80)


if __name__ == "__main__":
    main()
