# Transformer Sentiment Analysis

A sentiment analysis system using pre-trained transformer models (BERT, DistilBERT, RoBERTa) for 3-class text classification. Designed for both local development and AWS SageMaker Studio with S3 integration.

## Overview

This project provides a complete, modular sentiment analysis pipeline. It preprocesses raw text data, fine-tunes a transformer model, evaluates performance with detailed metrics, and optionally integrates with AWS S3 for data loading and artifact storage.

**Sentiment classes:** Negative (0) · Neutral (1) · Positive (2)

## Features

- Multi-model support: DistilBERT, BERT, RoBERTa (switchable via config)
- 3-class sentiment classification (negative / neutral / positive)
- Full train / validation / test pipeline with early stopping
- Automatic text preprocessing and flexible column detection
- Domain filtering (financial/stock domains extracted automatically when a `Domain` column is present)
- AWS SageMaker Studio compatibility with auto-detected paths
- S3 integration for data loading and artifact upload
- Mixed precision training (GPU) and gradient accumulation support

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended; CPU training is supported)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Local usage

1. Place your dataset in `./data/`. The loader looks for these filenames in order:
   - `sentiment_analysis_dataset.csv`
   - `train.csv`
   - `data.csv`

   The CSV must contain a text column and a sentiment column. Common names are detected automatically (`text`, `review`, `comment` for text; `sentiment`, `label`, `target` for labels).

2. Run the pipeline:
   ```bash
   python main.py
   ```

### With S3

```bash
export S3_BUCKET_NAME="your-bucket-name"
export S3_DATA_PREFIX="raw/sentiment-data/"   # path inside the bucket where the CSV lives
export USE_S3="true"
python main.py
```

The pipeline will download `sentiment_analysis_dataset.csv` from S3 before training, then upload the trained model and results when done.

## Configuration

All parameters live in [`config.py`](config.py):

```python
# Model — uncomment the one you want
MODEL_NAME = 'distilbert-base-uncased'  # default: fast, 40% smaller than BERT
# MODEL_NAME = 'bert-base-uncased'
# MODEL_NAME = 'roberta-base'

NUM_CLASSES = 3          # negative / neutral / positive

# Training
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
MAX_LENGTH = 128         # max token length per sample
GRADIENT_ACCUMULATION_STEPS = 4  # effective batch size = 128

# Early stopping
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_MIN_DELTA = 0.0005

# Data splits  (train 80% / val 10% / test 10%)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# S3 (overridden by environment variables)
S3_BUCKET_NAME = '...'
S3_DATA_PREFIX = 'raw/sentiment-data/'
S3_MODEL_PREFIX = 'raw/sentiment-data/models/'
S3_RESULTS_PREFIX = 'raw/sentiment-data/results/'
```

## Project Structure

```
SentimentAnalysis/
├── main.py                 # Pipeline entry point
├── config.py               # All hyperparameters and settings
├── data_preprocessing.py   # Data loading, cleaning, and splitting
├── bert_model.py           # Transformer model wrapper and dataset class
├── training.py             # Training loop with early stopping
├── evaluation.py           # Evaluation metrics and report generation
├── s3_utils.py             # AWS S3 download/upload helpers
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes data/, models/, results/, logs
├── data/                   # Place your CSV dataset here (git-ignored)
├── models/                 # Saved model checkpoints (git-ignored)
└── results/                # Metrics, reports, and logs (git-ignored)
```

## Output

After a successful run the following files are written locally (and uploaded to S3 if enabled):

| File | Description |
|---|---|
| `models/sentiment_model.pt` | Trained model weights + metadata |
| `results/training_metrics.txt` | Accuracy summary |
| `results/classification_report.txt` | Per-class precision / recall / F1 |
| `results/evaluation_results.txt` | Full results with training history |
| `results/sentiment_analysis.log` | Complete execution log |

## AWS SageMaker Integration

When the `SM_MODEL_DIR` environment variable is set (automatic in SageMaker training jobs), the pipeline reads data from `/opt/ml/input/data/training/` and writes the model to `SM_MODEL_DIR`.

```bash
# SageMaker entry point
python main.py train
```

## S3 Bucket Layout

```
your-bucket/
└── raw/sentiment-data/
    ├── sentiment_analysis_dataset.csv   # input data
    ├── models/
    │   └── sentiment_model.pt
    └── results/
        ├── training_metrics.txt
        ├── classification_report.txt
        └── sentiment_analysis.log
```

## Performance Tips

- **GPU**: mixed precision (`USE_MIXED_PRECISION`) and `pin_memory` are enabled automatically.
- **CPU**: `num_workers` is reduced to 2 and mixed precision is disabled automatically.
- Gradient accumulation (`GRADIENT_ACCUMULATION_STEPS = 4`) gives an effective batch size of 128 without increasing memory.
- Increase `EARLY_STOPPING_PATIENCE` if validation loss is noisy.

## License

Educational and research use.
