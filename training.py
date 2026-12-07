#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Training/evaluation loops."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from utils import roc_auc_safe


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total = 0
    crit = nn.BCEWithLogitsLoss()

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch)  # [B]
        y = batch.y.view(-1).float()  # [B]
        loss = crit(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        total += y.size(0)

    return total_loss / max(total, 1)


@torch.no_grad()
def eval_auc(model, loader, device):
    model.eval()
    ys = []
    ps = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        y = batch.y.view(-1).detach().cpu().numpy().astype(np.float32)
        ys.append(y)
        ps.append(prob)
    y_true = np.concatenate(ys, axis=0)
    y_score = np.concatenate(ps, axis=0)
    return roc_auc_safe(y_true, y_score)
