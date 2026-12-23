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

| Dataset | Classes | Train | Test | Train/class | Phases |
|---|---|---|---|---|---|
| Enzyme Reaction | 348 | 29,215 | 5,651 | ~84 | 7 |
| EC Number | 4,788 | 73,259 | 9,112 | ~15 | 7 |

## Main Results

Table 1 of the paper. Enzyme Reaction (348 classes) in the first five numeric
columns, EC Number (4,788 classes) in the last five. Mean ± std over 3 seeds.
Categories: LB = lower bound, Reg. = regularization, Rep. = replay,
Sub. = subspace, Proj. = projection, Proto. = prototype.

**Average Incremental Accuracy (%) ↑**

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LB | Naive | 13.7±0.5 | 12.6±1.5 | 7.4±1.4 | 13.4±0.7 | 10.7±0.5 | 25.4±1.6 | 23.5±1.4 | 8.6±0.3 | 20.7±0.8 | 21.4±0.2 |
| Joint | Joint MLP | 73.9±0.8 | 69.1±0.8 | 52.1±1.1 | 71.2±0.4 | 65.5±0.3 | 99.5±0.2 | 99.5±0.1 | 68.4±0.7 | 99.4±0.0 | 99.5±0.0 |
| Reg. | EWC | 21.8±4.0 | 17.7±4.1 | 6.9±1.1 | 20.8±4.0 | 15.0±1.8 | 45.2±5.4 | 40.2±2.9 | 8.7±1.2 | 32.6±1.8 | 40.2±1.3 |
| Rep. | Replay | 57.2±2.0 | 52.5±1.5 | 34.5±1.9 | 53.9±0.6 | 44.9±1.9 | 58.2±2.6 | 52.8±2.2 | 25.7±0.4 | 51.0±1.5 | 51.5±1.6 |
| Rep. | iCaRL | 62.5±0.6 | 56.4±0.8 | 36.9±0.8 | 60.1±0.8 | 51.2±0.4 | 59.5±1.7 | 52.9±2.1 | 24.0±1.9 | 50.6±1.0 | 52.2±0.9 |
| Rep. | DER++ | 66.8±3.1 | 61.2±5.2 | 33.1±2.7 | 62.0±1.8 | 54.7±5.0 | 64.5±5.1 | 59.4±5.7 | 25.9±2.9 | 57.9±6.7 | 56.3±6.5 |
| Rep. | RER | 56.4±1.4 | 52.3±2.1 | 34.6±1.6 | 54.6±1.0 | 45.8±1.8 | 58.2±2.5 | 52.7±2.3 | 25.8±0.7 | 50.9±1.5 | 51.4±1.6 |
| Sub. | EASE | 55.4±0.8 | 49.9±0.8 | 29.4±1.0 | 53.0±0.9 | 43.7±0.8 | 60.0±0.6 | 58.6±0.3 | 44.7±0.2 | 59.1±0.3 | 53.7±0.9 |
| Proj. | RanPAC | 74.3±0.0 | 70.5±0.0 | 21.8±0.0 | 73.5±0.0 | 65.8±0.0 | 82.2±0.0 | 79.9±0.0 | 26.1±0.0 | 84.7±0.0 | 79.0±0.0 |
| Proto. | FeTrIL | 64.1±6.6 | 46.9±6.4 | 31.0±4.5 | 47.6±5.6 | 43.0±4.9 | 47.6±6.9 | 46.5±6.3 | 23.8±4.2 | 46.0±6.2 | 46.3±6.5 |
| Proto. | FeCAM | 75.0±0.0 | 67.1±0.0 | 43.4±0.0 | 72.5±0.0 | 69.6±0.0 | 55.8±0.0 | 51.7±0.0 | 37.7±0.0 | 47.7±0.0 | 30.2±0.0 |

**Forgetting (%) ↓**

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LB | Naive | 76.3±1.2 | 73.3±1.5 | 54.9±3.0 | 73.3±0.9 | 68.9±1.0 | 85.1±2.3 | 86.3±2.0 | 52.6±5.7 | 87.6±1.5 | 85.6±0.7 |
| Reg. | EWC | 66.5±4.6 | 66.4±3.9 | 53.9±2.4 | 65.2±4.7 | 62.5±1.8 | 62.0±6.5 | 66.7±3.2 | 52.2±4.5 | 73.7±1.4 | 63.7±2.2 |
| Rep. | Replay | 23.0±2.5 | 24.7±2.1 | 24.2±1.3 | 25.3±0.2 | 28.0±1.2 | 47.5±3.4 | 52.8±3.7 | 36.1±5.0 | 53.6±2.8 | 51.7±2.8 |
| Rep. | iCaRL | 16.3±1.4 | 20.1±2.3 | 21.0±1.9 | 17.4±1.5 | 19.8±1.3 | 46.5±2.3 | 53.6±2.4 | 36.5±6.6 | 54.9±1.8 | 52.3±1.3 |
| Rep. | DER++ | 12.7±1.0 | 15.3±3.1 | 23.2±1.9 | 15.3±1.1 | 16.0±1.1 | 39.7±5.5 | 44.4±5.8 | 26.4±4.5 | 44.7±6.7 | 45.3±5.2 |
| Rep. | RER | 24.5±1.9 | 25.7±2.9 | 22.6±0.6 | 24.4±1.0 | 27.2±0.8 | 47.5±3.3 | 52.9±3.7 | 35.5±5.1 | 53.7±2.8 | 51.7±2.8 |
| Sub. | EASE | 11.0±2.0 | 9.9±3.4 | 12.7±2.0 | 11.6±1.7 | 9.8±1.7 | 8.0±0.7 | 6.7±0.3 | 5.8±1.0 | 6.6±1.2 | 9.1±1.0 |
| Proj. | RanPAC | 6.8±2.1 | 6.1±1.8 | 7.3±3.8 | 4.0±1.7 | 5.7±2.5 | 7.3±1.3 | 7.5±1.2 | 3.3±1.4 | 5.1±0.9 | 6.9±1.3 |
| Proto. | FeTrIL | 21.4±7.3 | 40.5±8.1 | 27.8±5.3 | 39.8±9.4 | 39.3±8.1 | 67.9±10.7 | 67.9±10.5 | 32.9±4.2 | 67.2±10.3 | 66.4±10.9 |
| Proto. | FeCAM | 5.8±1.6 | 8.0±0.9 | 9.8±2.6 | 5.6±0.7 | 6.1±1.2 | 3.4±1.1 | 3.4±1.3 | 3.9±1.4 | 3.8±1.2 | 4.6±1.5 |

**Plasticity (%) ↑**

| Cat. | Method | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert | ESM2-650M | ESM2-150M | GearNet-Edge | SaProt | ProtBert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LB | Naive | 79.1±0.7 | 75.4±0.8 | 54.4±1.6 | 76.3±0.4 | 69.7±0.3 | 98.4±0.7 | 97.5±0.7 | 53.6±5.2 | 95.8±1.2 | 94.8±0.8 |
| Reg. | EWC | 78.9±0.2 | 74.7±0.9 | 53.1±1.1 | 76.6±0.1 | 68.6±0.8 | 98.3±0.6 | 97.4±0.7 | 53.4±5.0 | 95.8±1.2 | 94.8±0.7 |
| Rep. | Replay | 76.9±0.3 | 73.7±1.1 | 52.0±2.6 | 75.1±0.4 | 68.7±0.6 | 98.2±0.6 | 97.3±0.7 | 53.6±4.0 | 95.7±1.1 | 94.6±0.8 |
| Rep. | iCaRL | 76.3±0.6 | 73.6±2.2 | 53.4±2.5 | 74.5±0.7 | 68.1±0.8 | 98.8±0.8 | 98.2±0.9 | 54.8±6.8 | 96.7±1.4 | 96.0±1.4 |
| Rep. | DER++ | 76.5±1.7 | 73.6±2.6 | 48.8±1.2 | 73.8±1.5 | 67.0±3.1 | 97.8±0.3 | 96.7±0.3 | 45.2±2.2 | 95.0±0.4 | 94.0±1.4 |
| Rep. | RER | 77.3±0.2 | 74.3±0.7 | 50.4±2.6 | 75.0±0.2 | 68.8±0.9 | 98.2±0.6 | 97.3±0.7 | 53.1±4.0 | 95.7±1.1 | 94.6±0.8 |
| Sub. | EASE | 64.2±1.4 | 58.4±2.1 | 40.3±2.4 | 62.9±0.6 | 51.8±1.4 | 66.9±0.8 | 64.2±0.4 | 49.6±0.7 | 64.6±1.2 | 61.4±0.5 |
| Proj. | RanPAC | 80.1±1.8 | 75.7±1.5 | 27.6±3.1 | 76.8±1.4 | 70.5±1.9 | 88.5±1.1 | 86.3±1.1 | 28.9±1.2 | 89.1±0.8 | 84.8±1.1 |
| Proto. | FeTrIL | 79.7±0.8 | 77.2±0.4 | 52.7±0.3 | 77.0±0.6 | 73.0±1.3 | 98.8±0.2 | 98.1±0.4 | 44.3±1.4 | 97.1±0.4 | 97.0±0.5 |
| Proto. | FeCAM | 80.0±1.4 | 73.9±0.8 | 51.8±2.2 | 77.2±0.5 | 74.8±1.0 | 58.7±0.8 | 54.6±1.1 | 41.0±1.2 | 50.9±1.0 | 34.1±1.3 |

No method is reliably strong across all five encoders on either dataset. Per-encoder results under the three alternative phase-construction protocols are in Appendix B.1 of the paper.

## Metrics

After each phase, every method is evaluated on all classes seen so far, producing an accuracy matrix R. We report:

**Average Accuracy**: final retained performance across all phases.

**Forgetting**: degradation from the best historical accuracy on each phase.

**Plasticity**: new-class acquisition accuracy at each phase.
