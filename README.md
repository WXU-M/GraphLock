# GraphLock for Molecular Graph Classification

This repository implements a task-oriented graph locking pipeline for molecular graph classification, based on the GraphLock framework.

GraphLock protects graph data by injecting task-conditioned perturbations into graph node representations. In this implementation, training and validation can be performed on locked graphs, while testing is performed on clean graphs to evaluate whether the target task becomes hard to learn from the locked data.

## Project Structure

```text
.
├── preprocess\_mol\_multitask.py   # Preprocess multi-task molecular datasets
├── main.py                       # Main training and graph-locking script
├── data.py                       # Dataset loading utilities
├── injectors.py                  # Task-conditioned perturbation injector
├── models.py                     # GNN backbone models
├── training.py                   # Training and evaluation loops
├── utils.py                      # Utilities for seed, folds, metrics, and PyG data handling
└── README.md
```

## Environment

Recommended environment:

```text
Python == 3.10
PyTorch == 2.1.0
torch-geometric == 2.4.0
ogb == 1.3.6
rdkit == 2023.09.5
numpy == 1.26.4
scikit-learn == 1.3.2
matplotlib == 3.8.2
```

Install dependencies:

```bash
pip install torch==2.1.0
pip install torch-geometric==2.4.0
pip install ogb==1.3.6 rdkit==2023.9.5 numpy==1.26.4 scikit-learn==1.3.2 matplotlib==3.8.2
```

If RDKit fails to install through pip, use conda:

```bash
conda install -c conda-forge rdkit=2023.09.5
```

For CUDA environments, install the PyTorch version matching your CUDA version from the official PyTorch index.

## Supported Datasets

The preprocessing script supports:

```text

tox21
sider
odor
```

`tox21` and `sider` are loaded through PyTorch Geometric MoleculeNet.

`odor` uses the OpenPOM curated odor dataset and requires RDKit for SMILES-to-graph conversion.

## Preprocessing

Run preprocessing first:

```bash
python preprocess\_mol\_multitask.py \\
  --dataset tox21 \\
  --root ./data \\
  --topN 3 \\
  --out\_dir ./prep/tox21\_top3 \\
  --seed 42
```

This command:

1. loads the Tox21 dataset,
2. computes the missing-label rate for each task,
3. selects the 3 tasks with the fewest missing labels,
4. keeps graphs that have valid labels for all selected tasks,
5. removes zero-edge graphs by default,
6. saves the preprocessing outputs to `./prep/tox21\_top3`.

The output directory contains:

```text
meta.json
kept\_graph\_ids.npy
selected\_task\_ids.npy
pairwise\_assoc.json
```

These files are required by `main.py`.

## GraphLock Training

Run task-oriented graph locking and training:

```bash
python main.py \\
  --pre\_dir ./prep/tox21\_top3 \\
  --task\_pos\_in\_selected 1 \\
  --inject\_task\_pos\_in\_selected 1 \\
  --use\_injector\_train \\
  --inject_eps 8.0 \\
  --save\_poisoned\_graphs \\
  --model GIN
```

This command trains a GIN model on the first selected task and uses the same task to define perturbation labels.

Important options:

|Argument|Description|
|-|-|
|`--pre\_dir`|Directory produced by `preprocess\_mol\_multitask.py`.|
|`--task\_pos\_in\_selected`|1-based position of the task used for training.|
|`--inject\_task\_pos\_in\_selected`|1-based position of the task used to generate perturbation labels.|
|`--use\_injector\_train`|Use locked graphs for training and validation.|
|`--save\_poisoned\_graphs`|Save the generated locked graph cache.|
|`--model`|GNN backbone. Examples: `GIN`, `GCN`, `GAT`, `GINE`, `Graphformer`.|
| `--inject_eps` | Perturbation scale. The code uses `eps / 255` internally. |
## Clean Baseline

To train without graph locking, remove the injector-related arguments:

```bash
python main.py \\
  --pre\_dir ./prep/tox21\_top3 \\
  --task\_pos\_in\_selected 1 \\
  --model GIN
```

This trains on clean graphs and evaluates on clean test graphs.

## Cross-Task Experiment

To test whether locking one task affects another task, use different values for the training task and the perturbation task.

Example: train on selected task 2, but generate perturbations using selected task 1:

```bash
python main.py \\
  --pre\_dir ./prep/tox21\_top3 \\
  --task\_pos\_in\_selected 2 \\
  --inject\_task\_pos\_in\_selected 1 \\
  --inject_eps 8.0 \\
  --use\_injector\_train \\
  --save\_poisoned\_graphs \\
  --model GIN
```

This can be used to evaluate cross-task interference.

## Model Choices

Available model choices include:

```text
GCN
GIN
GAT
Graphformer
GINE
GNNCert
```

Example with GCN:

```bash
python main.py \\
  --pre\_dir ./prep/tox21\_top3 \\
  --task\_pos\_in\_selected 1 \\
  --inject\_task\_pos\_in\_selected 1 \\
  --inject_eps 8.0 \\
  --use\_injector\_train \\
  --save\_poisoned\_graphs \\
  --model GCN
```

Example with GAT:

```bash
python main.py \\
  --pre\_dir ./prep/tox21\_top3 \\
  --task\_pos\_in\_selected 1 \\
  --inject\_task\_pos\_in\_selected 1 \\
  --inject_eps 8.0 \\
  --use\_injector\_train \\
  --save\_poisoned\_graphs \\
  --model GAT
```

## Default Training Settings

The main script uses:

```text
10-fold stratified cross-validation
1 fold for testing
1 validation fold selected from the remaining folds
early stopping by validation ROC-AUC
clean graphs for testing
locked graphs for training and validation when --use\_injector\_train is enabled
```

Default hyperparameters:

```text
hidden\_dim = 128
num\_layers = 5
dropout = 0.2
batch\_size = 128
learning\_rate = 1e-3
weight\_decay = 0.0
epochs = 500
patience = 50
seed = 42
```

## Output

When `--save\_poisoned\_graphs` is enabled, locked graph artifacts are saved under:

```text
<pre\_dir>/poisoned\_cache/
```

For the example above, the default cache path is:

```text
./prep/tox21\_top3/poisoned\_cache/
```

The script also prints fold-level training information and ROC-AUC results.

## Notes

* `--pre\_dir` must contain `meta.json`, `kept\_graph\_ids.npy`, and `selected\_task\_ids.npy`.
* The preprocessing script selects tasks with the fewest missing labels when using `--topN`.
* Test graphs remain clean even when graph locking is enabled.
* Use the same `--pre\_dir` path in training as the `--out\_dir` path used in preprocessing.

