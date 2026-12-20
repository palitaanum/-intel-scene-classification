# Natural Scene Classification — Intel Image Classification

Final project, Group 6. Goal: classify natural and urban scene photographs into six classes —
**buildings, forest, glacier, mountain, sea, street**.

Dataset: [Intel Image Classification (Kaggle)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
— 14,034 training and 3,000 test images (150×150 RGB JPEG), plus 7,301 unlabeled images that we do not use.

**Team:** Arshak Zatikyan, Arnak Muradyan, Ani Virabyan, Sokrat Arakelyan, Robert Adamyan

## Project structure

```
├── src/
│   ├── config.py          # paths, class names, seed, defaults
│   ├── download_data.py   # fetch + extract the dataset into data/
│   ├── data.py            # indexing, stratified split, Dataset, transforms, dataloaders
│   ├── eda.py             # image properties, corruption and duplicate checks
│   ├── models.py          # SimpleCNN baseline + pretrained backbones
│   ├── train.py           # training loop / CLI
│   ├── evaluate.py        # predictions, metrics, confusion analysis / CLI
│   ├── experiments.py     # experiment registry: one config per run, cached results
│   └── utils.py           # seeding, device selection
├── notebooks/
│   ├── 01_eda.ipynb       # exploratory data analysis (no modelling)
│   ├── 02_baseline.ipynb  # baseline CNN
│   ├── 03_experiments.ipynb   # (planned) augmentation, transfer learning, label smoothing
│   └── 04_evaluation.ipynb    # (planned) final test metrics + error analysis
├── tests/                 # pytest sanity checks (splits, leakage, loaders, models)
├── docs/PROJECT_GUIDE.md  # full project guide for the team (Armenian)
├── splits/                # train/val/test CSVs — fixed, shared by every experiment
├── reports/figures/       # figures exported by the notebooks
├── reports/runs/          # training history and metrics per experiment (JSON)
└── requirements.txt
```

`data/` and `checkpoints/` are not tracked in git.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10–3.12
pip install -r requirements.txt
python -m src.download_data                          # ~350 MB into ./data
```

## Usage

```bash
# train (best checkpoint by validation accuracy -> checkpoints/<name>.pt)
python -m src.train --name baseline --model simple_cnn --epochs 15
python -m src.train --name resnet18_ft --model resnet18 --augment light --lr 3e-4

# evaluate a checkpoint
python -m src.evaluate --name baseline --split val

# run every registered experiment that has no saved result yet
python -m src.experiments

# sanity checks
pytest -q
```

The notebooks call the same functions from `src/`, so they stay short and reproducible (seed 42).

## Data split

The dataset ships without a validation set. We split `seg_train` 85/15 (stratified, fixed seed) into
train/val and keep `seg_test` untouched as the final test set, used only once for the final numbers.

| split | images |
|---|---|
| train | 11,905 |
| val | 2,101 |
| test | 3,000 |

## Key EDA findings (`notebooks/01_eda.ipynb`)

- Classes are nearly balanced (max/min ratio 1.15 in train) → plain cross-entropy, accuracy + macro-F1.
- 99.7% of images are 150×150; 55 are shorter (height 72–149) → resize to 150×150. No corrupted files.
- All files are 3-channel RGB, but 4.6% are effectively grayscale, concentrated in `street` (14%).
- 18 groups of exact duplicates: 3 leak between train and test, and 13 carry **two different labels**
  (glacier/mountain, buildings/street, mountain/sea) — direct evidence of label noise.
  We drop 28 such images from the training split; the test set is left as is.

## Results

| experiment | model | val acc | test acc | macro-F1 |
|---|---|---|---|---|
| baseline | SimpleCNN (0.39M params), no augmentation | 0.889 | _final eval pending_ | 0.890 (val) |
