# ProteinCIL: Class-Incremental Learning on Frozen Protein Representations

Official implementation and benchmark for:

Do Vision CIL Methods Transfer to Protein? A Diagnostic Benchmark of Frozen Protein Encoders

Accepted at NeurIPS 2026 Workshop on Continual Learning for Foundation Models and Agents (CL4FM Agents).

## Repository Structure

```
ProteinCIL/
├── methods/                  # CIL baselines (one file per method)
│   ├── _common.py            # Shared: classifier, training, evaluation, replay buffer
│   ├── naive.py              # Naive fine-tuning (lower bound)
│   ├── joint.py              # Joint training (upper bound)
│   ├── ewc.py                # Elastic Weight Consolidation
│   ├── replay.py             # Experience Replay
│   ├── icarl.py              # iCaRL
│   ├── derpp.py              # DER++
│   ├── fetril.py             # FeTrIL
│   ├── rer.py                # Relational Experience Replay
│   ├── fecam.py              # FeCAM (shared Mahalanobis prototype)
│   ├── ranpac.py             # RanPAC (random projection + ridge)
│   └── ease.py               # EASE (expandable subspace ensemble)
├── diagnose/                 # Diagnostic analysis scripts
│   ├── _common.py            # Shared data loading for diagnostics
│   ├── diag_gradient.py      # Gradient signal analysis (Hypothesis A)
│   ├── diag_geometry.py      # Embedding geometry analysis (Hypothesis B)
│   ├── diag_covariance.py    # Covariance granularity experiments
│   ├── diag_confusion.py     # Cross-family confusion analysis
│   └── diag_forgetting.py    # Forgetting pattern analysis
├── build_canonical.py        # Step 1: Raw data -> canonical.json
├── extract.py                # Step 2: Canonical data -> cached embeddings
├── run.py                    # Step 3: Main benchmark runner (EC-first phases)
├── run_protocols.py          # Step 3b: Protocol robustness experiments
└── requirements.txt
```

## Quick Start


### 1. Prepare raw data

Organise your raw data under a single root directory (e.g. `./raw_data`):

```
raw_data/
├── CLEAN/app/data/                   # EC Number: split70.csv, split30.csv
├── ec_number_pdb/                    # EC Number: AlphaFold PDB files ({uid}.pdb)
├── ec_number_3di/3di.fasta           # EC Number: Foldseek 3Di tokens
├── enzyme_reaction_raw/              # Enzyme Reaction: TorchDrug download
│   └── EnzymeCommission/             #   PDB files (train/, test/, valid/)
├── enzyme_reaction_records/          # Enzyme Reaction: train_records.json, test_records.json, ec_list.json
└── enzyme_reaction_3di/3di.fasta     # Enzyme Reaction: Foldseek 3Di tokens
```

**Data sources:**

| Dataset | Source |
|---|---|
| Enzyme Reaction | TorchDrug EnzymeCommission dataset |
| EC Number | CLEAN split (Enzyme Commission numbers) |
| PDB structures | AlphaFold v4 predicted structures |
| 3Di tokens | Generated with Foldseek from PDB files |

Then build the canonical format:

```bash
python build_canonical.py --dataset enzyme_reaction --raw_root ./raw_data
python build_canonical.py --dataset ec_number --raw_root ./raw_data
```

This creates `data/{dataset}/canonical.json` and `data/{dataset}/ec_numbers.json`.

### 2. Extract embeddings

```bash
python extract.py --dataset enzyme_reaction --encoder esm2_650m
python extract.py --dataset ec_number --encoder esm2_650m
```

For GearNet, set the checkpoint path:

```bash
export GEARNET_CHECKPOINT=/path/to/mc_gearnet_edge.pth
python extract.py --dataset enzyme_reaction --encoder gearnet_edge
```

Available encoders: `esm2_650m`, `esm2_150m`, `protbert`, `saprot`, `gearnet_edge`.

This caches embeddings under `data/{dataset}/{encoder}/`.

### 3. Run benchmark

```bash
# Run all methods on all encoders/datasets/seeds
python run.py

# Run specific methods/encoders
python run.py --method ewc --method replay --encoder esm2_650m --dataset enzyme_reaction --seed 0
```

### 4. Run protocol robustness experiments

```bash
python run_protocols.py \
  --method ewc --method replay --method ranpac --method fecam_common \
  --protocol random --protocol finer_ec --protocol mixed \
  --dataset enzyme_reaction --dataset ec_number
```

### 5. Run diagnostics

```bash
cd diagnose
python diag_gradient.py    # Gradient signal analysis
python diag_geometry.py    # Embedding geometry
python diag_covariance.py  # Covariance granularity
python diag_confusion.py   # Cross-family confusions
```


## Encoders

| Encoder | Type | Embedding dim |
|---|---|---|
| ESM2-650M | Sequence PLM | 1280 |
| ESM2-150M | Sequence PLM | 640 |
| ProtBert | Sequence PLM | 1024 |
| GearNet-Edge | Structure GNN | 3072 |
| SaProt | Seq+Struct fusion | 1280 |

## Datasets

Counts are the final cached sequence-encoder splits. Structure-dependent encoders
(GearNet-Edge, SaProt) additionally exclude samples without a matched structure.
For EC Number the test set is disjoint from the training set by UniProt accession.

| Dataset | Classes | Train | Test | Train/class | Phases |
|---|---|---|---|---|---|
| Enzyme Reaction | 348 | 15,128 | 1,855 | ~43 | 7 |
| EC Number | 3,932 | 64,161 | 8,106 | ~16 | 7 |

## Main Results

Mean ± std over 3 seeds. Categories: LB = lower bound, Reg. = regularization,
Rep. = replay, Sub. = subspace, Proj. = projection, Proto. = prototype.

### Average Accuracy (%) ↑

*Enzyme Reaction (348 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 13.7±0.5 | 12.6±1.5 | 7.4±1.4 | 13.4±0.7 | 10.7±0.5 |
| Joint | Joint MLP | 73.9±0.8 | 69.1±0.8 | 52.1±1.1 | 71.2±0.4 | 65.5±0.3 |
| Reg. | EWC | 21.8±4.0 | 17.7±4.1 | 6.9±1.1 | 20.8±4.0 | 15.0±1.8 |
| Rep. | Replay | 57.2±2.0 | 52.5±1.5 | 34.5±1.9 | 53.9±0.6 | 44.9±1.9 |
| Rep. | iCaRL | 62.5±0.6 | 56.4±0.8 | 36.9±0.8 | 60.1±0.8 | 51.2±0.4 |
| Rep. | DER++ | 66.8±3.1 | 61.2±5.2 | 33.1±2.7 | 62.0±1.8 | 54.7±5.0 |
| Rep. | RER | 56.4±1.4 | 52.3±2.1 | 34.6±1.6 | 54.6±1.0 | 45.8±1.8 |
| Sub. | EASE | 55.4±0.8 | 49.9±0.8 | 29.4±1.0 | 53.0±0.9 | 43.7±0.8 |
| Proj. | RanPAC | 74.3±0.0 | 70.5±0.0 | 21.8±0.0 | 73.5±0.0 | 65.8±0.0 |
| Proto. | FeCAM | 75.0±0.0 | 67.1±0.0 | 43.4±0.0 | 72.5±0.0 | 69.6±0.0 |

*EC Number (3,932 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 19.0±0.9 | 18.3±1.1 | 9.5±1.3 | 16.7±0.7 | 16.8±0.8 |
| Joint | Joint MLP | 73.7±0.3 | 71.3±0.8 | 55.6±0.1 | 72.0±1.0 | 71.8±0.8 |
| Reg. | EWC | 32.2±1.7 | 27.4±1.4 | 9.8±1.5 | 25.6±0.7 | 30.6±3.1 |
| Rep. | Replay | 50.4±1.1 | 46.3±1.1 | 26.6±1.7 | 44.1±0.7 | 45.4±1.3 |
| Rep. | iCaRL | 54.3±3.6 | 52.4±5.0 | 27.7±2.2 | 49.7±4.5 | 50.2±3.9 |
| Rep. | DER++ | 59.9±5.9 | 53.6±6.8 | 31.3±5.7 | 52.2±7.2 | 54.0±6.6 |
| Rep. | RER | 50.6±1.2 | 45.8±1.6 | 26.7±2.0 | 44.5±0.5 | 45.4±1.3 |
| Sub. | EASE | 44.1±0.7 | 43.8±0.4 | 29.3±0.2 | 44.3±0.7 | 38.5±0.2 |
| Proj. | RanPAC | 71.2±0.0 | 65.9±0.0 | 24.8±0.0 | 66.5±0.0 | 59.9±0.0 |
| Proto. | FeCAM | 43.0±0.0 | 38.3±0.0 | 23.1±0.0 | 33.9±0.0 | 16.9±0.0 |

### Forgetting (%) ↓

*Enzyme Reaction (348 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 76.3±1.2 | 73.3±1.5 | 54.9±3.0 | 73.3±0.9 | 68.9±1.0 |
| Reg. | EWC | 66.5±4.6 | 66.4±3.9 | 53.9±2.4 | 65.2±4.7 | 62.5±1.8 |
| Rep. | Replay | 23.0±2.5 | 24.7±2.1 | 24.2±1.3 | 25.3±0.2 | 28.0±1.2 |
| Rep. | iCaRL | 16.3±1.4 | 20.1±2.3 | 21.0±1.9 | 17.4±1.5 | 19.8±1.3 |
| Rep. | DER++ | 12.7±1.0 | 15.3±3.1 | 23.2±1.9 | 15.3±1.1 | 16.0±1.1 |
| Rep. | RER | 24.5±1.9 | 25.7±2.9 | 22.6±0.6 | 24.4±1.0 | 27.2±0.8 |
| Sub. | EASE | 11.0±2.0 | 9.9±3.4 | 12.7±2.0 | 11.6±1.7 | 9.8±1.7 |
| Proj. | RanPAC | 6.8±2.1 | 6.1±1.8 | 7.3±3.8 | 4.0±1.7 | 5.7±2.5 |
| Proto. | FeCAM | 5.8±1.6 | 8.0±0.9 | 9.8±2.6 | 5.6±0.7 | 6.1±1.2 |

*EC Number (3,932 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 68.0±1.4 | 66.0±1.6 | 58.2±1.6 | 68.6±1.3 | 68.1±1.1 |
| Reg. | EWC | 51.8±2.0 | 55.0±1.4 | 57.0±1.5 | 57.6±0.3 | 51.6±3.2 |
| Rep. | Replay | 31.0±1.8 | 33.2±0.9 | 36.9±1.8 | 36.1±1.1 | 34.2±1.1 |
| Rep. | iCaRL | 24.5±5.0 | 24.2±6.5 | 36.4±2.5 | 28.2±5.8 | 26.8±4.8 |
| Rep. | DER++ | 19.5±2.3 | 22.4±2.6 | 28.6±1.7 | 23.2±2.3 | 22.8±2.9 |
| Rep. | RER | 31.2±1.7 | 33.0±1.5 | 36.7±2.0 | 35.4±1.2 | 34.0±1.2 |
| Sub. | EASE | 7.0±1.0 | 6.1±0.8 | 6.0±1.3 | 6.9±1.4 | 7.1±1.0 |
| Proj. | RanPAC | 6.1±0.9 | 6.4±1.2 | 3.3±1.1 | 5.5±1.3 | 7.0±1.4 |
| Proto. | FeCAM | 2.9±1.3 | 3.6±1.6 | 4.6±1.6 | 3.2±1.1 | 3.7±1.4 |

### Plasticity (%) ↑

*Enzyme Reaction (348 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 79.1±0.7 | 75.4±0.8 | 54.4±1.6 | 76.3±0.4 | 69.7±0.3 |
| Reg. | EWC | 78.9±0.2 | 74.7±0.9 | 53.1±1.1 | 76.6±0.1 | 68.6±0.8 |
| Rep. | Replay | 76.9±0.3 | 73.7±1.1 | 52.0±2.6 | 75.1±0.4 | 68.7±0.6 |
| Rep. | iCaRL | 76.3±0.6 | 73.6±2.2 | 53.4±2.5 | 74.5±0.7 | 68.1±0.8 |
| Rep. | DER++ | 76.5±1.7 | 73.6±2.6 | 48.8±1.2 | 73.8±1.5 | 67.0±3.1 |
| Rep. | RER | 77.3±0.2 | 74.3±0.7 | 50.4±2.6 | 75.0±0.2 | 68.8±0.9 |
| Sub. | EASE | 64.2±1.4 | 58.4±2.1 | 40.3±2.4 | 62.9±0.6 | 51.8±1.4 |
| Proj. | RanPAC | 80.1±1.8 | 75.7±1.5 | 27.6±3.1 | 76.8±1.4 | 70.5±1.9 |
| Proto. | FeCAM | 80.0±1.4 | 73.9±0.8 | 51.8±2.2 | 77.2±0.5 | 74.8±1.0 |

*EC Number (3,932 classes)*

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|
| LB | Naive | 77.3±0.6 | 74.9±0.3 | 59.4±0.8 | 75.5±0.4 | 75.1±0.2 |
| Reg. | EWC | 76.6±0.6 | 74.6±0.4 | 58.7±1.0 | 75.0±0.7 | 74.8±0.4 |
| Rep. | Replay | 77.0±0.9 | 74.7±0.4 | 57.9±0.4 | 75.0±0.3 | 74.6±0.4 |
| Rep. | iCaRL | 75.3±0.9 | 73.2±0.6 | 58.8±0.1 | 73.8±0.7 | 73.2±0.3 |
| Rep. | DER++ | 76.6±4.1 | 72.8±4.7 | 55.1±3.9 | 71.9±5.2 | 73.4±4.0 |
| Rep. | RER | 77.3±0.3 | 74.1±0.6 | 57.7±0.4 | 74.9±0.6 | 74.5±0.3 |
| Sub. | EASE | 50.0±1.6 | 49.0±0.6 | 34.4±0.9 | 50.1±1.4 | 44.5±0.8 |
| Proj. | RanPAC | 76.4±0.8 | 71.4±1.0 | 27.6±0.9 | 71.2±1.1 | 65.9±1.2 |
| Proto. | FeCAM | 45.5±1.1 | 41.3±1.3 | 27.0±1.4 | 36.7±0.9 | 20.1±1.2 |

FeCAM uses a ridge-regularized shared covariance (`methods/fecam.py`).
`methods/fetril.py` (FeTrIL) is implemented in this repository but is not included
in the tables above. No method is reliably strong across all five encoders on
either dataset.

## Metrics

After each phase, every method is evaluated on all classes seen so far, producing an accuracy matrix R. We report:

**Average Accuracy**: final retained performance across all phases.

**Forgetting**: degradation from the best historical accuracy on each phase.

**Plasticity**: new-class acquisition accuracy at each phase.
