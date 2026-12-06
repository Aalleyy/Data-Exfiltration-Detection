# Data Exfiltration Detection

A multi-agent insider-threat detection system built around the CERT r6.2
dataset. The pipeline extracts daily user-behavior features, assigns
ground-truth insider labels, trains multiple detection agents, combines their
signals through a shared blackboard, evaluates the results, and exports
deployment artifacts.

## Project overview

The system has four sequential stages:

1. **Preprocessing** (`scripts/01_preprocess.py`)
   - Reads the CERT activity CSV files.
   - Builds behavioral and exfiltration-related features.
   - Assigns labels from the CERT insider answer file.
   - Creates chronological train, validation, and test datasets.
2. **Training** (`scripts/02_train_models.py`)
   - Agent 1: Contractive Autoencoder anomaly detector.
   - Agent 2: zero-shot NLP semantic scanner using `all-mpnet-base-v2`.
   - Agent 3: temporal drift detector using user and global baselines.
   - Agent 4: Isolation Forest/rank-fusion orchestrator.
3. **Evaluation** (`scripts/03_evaluate.py`)
   - Runs independent scoring.
   - Generates consensus feedback through the shared blackboard.
   - Runs feedback-calibrated scoring and writes metrics, reports, and plots.
4. **Export** (`scripts/04_export_models.py`)
   - Copies the trained artifacts and configuration into `deployment/`.

The complete pipeline is orchestrated by [`run_pipeline.py`](run_pipeline.py).
Detailed architecture and pipeline notes are available under
[`docs/`](docs/).

## Repository structure

```text
.
├── config/                 # Central pipeline configuration
├── data/                   # Generated processed data and splits
├── docs/                   # Architecture and pipeline documentation
├── models/                 # Generated model and evaluation artifacts
├── scripts/                # Pipeline stage entry points
├── src/                    # Agents, data processing, models, and evaluation
├── .gitignore
├── README.md
└── run_pipeline.py
```

## Requirements

- Python 3.10 or newer
- A CPU or CUDA-enabled PyTorch installation
- Access to the CERT r6.2 dataset
- Enough disk space for the raw and processed datasets
- Network access on the first run so `sentence-transformers` can download
  `all-mpnet-base-v2`, unless the model is already cached locally

The repository does not currently include a `requirements.txt` or
`pyproject.toml`. Install the Python dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas pyyaml scikit-learn matplotlib seaborn sentence-transformers
```

Install PyTorch using the command recommended for your operating system and
CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).
For a CPU-only environment, a typical installation is:

```bash
python -m pip install torch
```

## Files required but not included

The following inputs are intentionally excluded from Git because they are
large, private, or generated:

### CERT r6.2 raw dataset

Place the extracted dataset at:

```text
DatasetsRaw/r6.2/
├── logon.csv
├── device.csv
├── file.csv
├── email.csv
├── http.csv
└── answers/
    └── insiders.csv
```

These paths are configured in [`config/config.yaml`](config/config.yaml).
The raw dataset must be obtained separately from its permitted source.

### Generated preprocessing artifacts

Stage 1 creates these files:

```text
data/processed/
├── data_exfiltration_content_dataset_updated.csv
├── datasets.pkl
└── user_mapping.pkl
```

It also creates `models/scaler.pkl`.

### Generated model artifacts

Training creates or requires:

```text
models/
├── agent1_cae_v10ds.pth
├── agent3_baselines_v10ds.pkl
├── agent4_orchestrator_v10ds.pkl
└── scaler.pkl
```

Agent 2 is zero-shot and does not require a trained checkpoint. Its
`all-mpnet-base-v2` model is downloaded and cached by
`sentence-transformers`.

Evaluation outputs are written to `models/evaluation/`, and export outputs are
written to `deployment/`. These generated paths are ignored by Git.

## Setup and usage

From the repository root:

```bash
git clone https://github.com/Aalleyy/Data-Exfiltration-Detection.git
cd Data-Exfiltration-Detection
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas pyyaml scikit-learn matplotlib seaborn sentence-transformers
python -m pip install torch
```

After placing the CERT dataset in `DatasetsRaw/r6.2/`, run all stages:

```bash
python run_pipeline.py
```

Individual stages can also be run in order:

```bash
python -m scripts.01_preprocess
python -m scripts.02_train_models
python -m scripts.03_evaluate
python -m scripts.04_export_models
```

The default configuration targets CUDA. For CPU execution, change
`hardware.device` to `cpu` in [`config/config.yaml`](config/config.yaml).
Other training parameters, feature definitions, downsampling limits, and
blackboard thresholds are configured in the same file.

## Running without the raw dataset

The full pipeline cannot start from a clean clone without the CERT raw CSVs.
If the generated processed datasets and model artifacts are supplied
separately, stages 2–4 can run without re-running preprocessing. Evaluation
still requires the processed `datasets.pkl` and all model files referenced by
the configuration.

## Outputs

Evaluation produces per-agent metrics, classification reports, confusion
matrices, ROC curves, and precision-recall curves under
`models/evaluation/`. Stage 4 copies the deployable artifacts and
`config.yaml` into `deployment/`.

## Documentation

- [System architecture](docs/Architecture/System%20Architecture.md)
- [Pipeline overview](docs/Pipeline/Pipeline%20Overview.md)
- [Configuration reference](docs/Reference/Configuration%20Reference.md)
- [File map](docs/Reference/File%20Map.md)
