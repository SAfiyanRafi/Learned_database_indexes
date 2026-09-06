# Research Implementation of Learned Database Indexes (RMI vs B+ Tree)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Supported-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A research-driven implementation evaluating **Learned Database Indexes** — specifically **Recursive Model Indexes (RMI)** — as a high-performance alternative to traditional **B+ Tree** indexing structures for sorted key lookup operations.

## Overview

Traditional database engines rely on B+ Trees to achieve $O(\log N)$ search latency. Learned index structures treat indexing as a regression problem: predicting the position of a key within a sorted array using machine learning models.

This repository implements the data pipeline, training infrastructure, and comparative benchmarking framework for Recursive Model Indexing (RMI), evaluating lookup accuracy, prediction error bounds, and evaluation overhead against baseline search trees.

## Key Features

* **Recursive Model Indexing (RMI)**: Multi-stage neural/linear regression model hierarchy for position approximation.
* **Data Preprocessing Pipeline**: Synthetic and real-world dataset loaders, normalization, and cumulative distribution function (CDF) mapping.
* **Training & Fine-Tuning Suite**: Automated training procedures for model parameters across index stages.
* **Evaluation & Benchmarking Engine**: Empirical metric computation comparing lookup latency, memory consumption, error bounds, and position accuracy.

## Architecture & How It Works

```mermaid
flowchart TD
    Key[Query Key Target] --> RootModel[Stage 0: Root Model / Neural Network]
    RootModel -->|Predict Position| LeafModel[Stage 1: Leaf Regression Model]
    LeafModel -->|Predict Position| ArrayPos[Approximate Position]
    ArrayPos -->|Local Search Window| FinalVal[(Data Array / Record)]
```

1. **Root Stage**: Accepts the lookup key and maps it to a specific sub-model in the child stage based on the dataset's CDF.
2. **Leaf Stage**: The selected leaf model predicts the exact index position within a bounded error range $E$.
3. **Local Search**: A localized binary or exponential search within $[\text{pos} - E, \text{pos} + E]$ pinpointing the exact record.

## Tech Stack

* **Programming Language**: Python 3.10+
* **Machine Learning**: PyTorch, scikit-learn, NumPy, Pandas
* **Visualization & Analytics**: Matplotlib, Seaborn
* **Data Processing**: Custom loading & preprocessing pipelines (`data/load_data.py`, `data/preprocess.py`)

## Project Structure

```text
Learned_database_indexes/
├── data/
│   ├── load_data.py      # Dataset Ingestion & Synthetic Key Generators
│   └── preprocess.py    # Key Normalization & CDF Mapping Utilities
├── models/
│   └── learned_index.py # RMI Architecture & Model Definitions
├── training/
│   ├── dataset.py        # PyTorch Dataset Wrappers
│   ├── train.py          # Multi-Stage RMI Training Loop
│   └── evaluate.py       # Benchmark Evaluation & Error Bound Metrics
└── utils/
    ├── dataset_info.py   # Dataset Statistics & Metadata Helpers
    └── system_info.py    # Hardware & System Benchmarking Utilities
```

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/SAfiyanRafi/Learned_database_indexes.git
cd Learned_database_indexes

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

pip install numpy pandas scikit-learn matplotlib torch
```

### 2. Train Learned Index Models
```bash
python -m training.train
```

### 3. Evaluate Performance & Benchmarks
```bash
python -m training.evaluate
```

## Related Projects

* **[`dash_UI`](https://github.com/SAfiyanRafi/dash_UI)**: The interactive Plotly & Dash web dashboard designed to visualize the experimental benchmarks produced by this engine.

## License

This project is open-source under the [MIT License](LICENSE).
