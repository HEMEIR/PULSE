# PULSE: Proxy-driven Updatable Latent Sequence Estimator for Mitigating Data Heterogeneity in Federated Learning

## Introduction

PULSE is a proxy-based federated learning algorithm that dynamically adjusts client aggregation weights through a temporal controller, thereby improving model performance in non-IID (Non-Independent and Identically Distributed) data scenarios.

Key Features:
- Uses proxy accuracy instead of real accuracy for data-free evaluation
- Transformer-based temporal controller predicts future accuracy trends
- Dynamically adjusts aggregation temperature parameter beta based on predictions

## System Requirements

- Python 3.8+
- PyTorch 1.8+
- CUDA 10.2+ (GPU acceleration recommended)

## Installation

```bash
# Install basic dependencies
pip install torch torchvision numpy scikit-learn matplotlib ujson calmsize torchtext

# If using GPU, ensure PyTorch matches your CUDA version
# For example, CUDA 11.8:
# pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Dataset Preparation

### Directory Structure

The project includes the Cifar100 dataset by default, located in the `dataset/Cifar100/` directory:

```
dataset/
├── Cifar100/
│   ├── rawdata/          # Raw data
│   ├── train/            # Training data (20 clients)
│   │   ├── 0.npz
│   │   ├── 1.npz
│   │   └── ...
│   ├── test/             # Testing data (20 clients)
│   └── config.json       # Dataset configuration
└── utils/                # Data preprocessing utilities
```

### Custom Dataset

To use a custom dataset, follow these steps:

1. Place raw data in the `dataset/{dataset_name}/rawdata/` directory
2. Use the `separate_data` function in `dataset/utils/dataset_utils.py` to partition data
3. Save partitioned data as `.npz` files, one file per client
4. Create a `config.json` file containing `num_clients`, `num_classes`, and other information

**Note**: The model must implement a `base` attribute (feature extractor) or `get_features` method, otherwise PULSE cannot extract client representations for temporal prediction.

## Running PULSE

### Basic Command

```bash
cd system
python main.py
```

### Running with Parameters

```bash
cd system

# Use Cifar10 dataset, ResNet18 model, run 1000 rounds
python main.py -data Cifar10 -m ResNet18 -gr 1000 -ncl 10

# Run on CPU
python main.py -dev cpu

# Specify GPU device
python main.py -did 1

# Adjust number of clients and participation ratio
python main.py -nc 50 -jr 0.5

# Set local training epochs and learning rate
python main.py -ls 5 -lr 0.01
```

### Full Parameter List

| Parameter | Short | Default | Description |
|-----------|-------|---------|-------------|
| `--goal` | `-go` | test | Experiment goal |
| `--device` | `-dev` | cuda | Running device (cpu/cuda) |
| `--device_id` | `-did` | 0 | GPU device ID |
| `--dataset` | `-data` | Cifar100 | Dataset name |
| `--num_classes` | `-ncl` | 100 | Number of classes |
| `--model` | `-m` | ResNet18 | Model name |
| `--batch_size` | `-lbs` | 32 | Batch size |
| `--local_learning_rate` | `-lr` | 0.005 | Local learning rate |
| `--global_rounds` | `-gr` | 2000 | Number of global rounds |
| `--local_epochs` | `-ls` | 1 | Local training epochs |
| `--algorithm` | `-algo` | PULSE | Algorithm name |
| `--num_clients` | `-nc` | 20 | Total number of clients |
| `--join_ratio` | `-jr` | 1 | Ratio of clients per round |
| `--eval_gap` | `-eg` | 10 | Evaluation interval rounds |
| `--feature_dim` | `-fd` | 512 | Feature dimension |
| `--client_drop_rate` | `-cdr` | 0.0 | Client dropout rate |

### Supported Models

- **MLR**: Multi-layer Logistic Regression (for MNIST/Cifar10)
- **CNN**: Convolutional Neural Network (for image datasets)
- **DNN**: Deep Neural Network (for tabular data)
- **ResNet18**: ResNet-18 (recommended for image classification)
- **ResNet10**: ResNet-10
- **ResNet34**: ResNet-34
- **Transformer**: Transformer model (for text tasks)
- **HARCNN**: HAR-specialized CNN (for sensor data)

## Project Structure

```
PULSE/
├── dataset/                    # Dataset directory
│   ├── Cifar100/               # Cifar100 dataset
│   │   ├── rawdata/            # Raw data
│   │   ├── train/              # Training data
│   │   ├── test/               # Testing data
│   │   └── config.json         # Dataset configuration
│   └── utils/                  # Data preprocessing utilities
│       ├── HAR_utils.py        # HAR dataset utilities
│       ├── dataset_utils.py    # General dataset partitioning utilities
│       └── language_utils.py   # Language model utilities
│
└── system/                     # Core code
    ├── main.py                 # Entry file
    ├── flcore/                 # Federated learning core modules
    │   ├── clients/            # Client implementations
    │   │   ├── clientbase.py   # Client base class
    │   │   └── clientpulse.py  # PULSE client
    │   ├── servers/            # Server implementations
    │   │   ├── serverbase.py   # Server base class
    │   │   └── serverpulse.py  # PULSE server (with temporal controller)
    │   └── trainmodel/         # Model definitions
    │       ├── models.py       # Base models
    │       ├── resnet.py       # ResNet model (with feature extraction support)
    │       └── transformer.py  # Transformer model
    └── utils/                  # Utility functions
        ├── data_utils.py       # Data reading utilities
        ├── mem_utils.py        # Memory monitoring utilities
        └── dlg.py              # Gradient leakage evaluation utilities
```

## Key Module Descriptions

### TemporalTempController

Located in `flcore/servers/serverpulse.py`, a Transformer encoder-based temporal controller:
- Input: Client representation sequence `[L, D]`
- Output: Predicted next-step proxy accuracy

### clientPULSE

Located in `flcore/clients/clientpulse.py`, the PULSE client implementation:
- Computes local proxy accuracy
- Performs local training
- Extracts feature representation vectors

### ResNet (Feature Extraction Support)

Located in `flcore/trainmodel/resnet.py`, an enhanced ResNet:
- `_extract_features()`: Extracts feature vectors (without classification head)
- `get_features()`: PULSE-compatible interface

## Output Results

After training completes, the program outputs:
- Best local model accuracy on local test sets
- Best global model accuracy on global test set
- Best proxy accuracy
- Average time cost per round

Results are saved to `{algorithm}-{dataset}-result.txt`.

## FAQ

### Q1: Error "Model must define 'base' attribute or 'get_features' method"

**Reason**: PULSE needs to extract feature vectors from the model for temporal prediction, but the current model does not implement the required interface.

**Solution**:
- Use a model with feature extraction support (e.g., ResNet)
- Or implement the `base` attribute or `get_features` method in your custom model

### Q2: CUDA not available

**Solution**:
```bash
python main.py -dev cpu
```

### Q3: Dataset not found

Ensure the dataset is properly placed in the `dataset/{dataset_name}/` directory, with `train/`, `test/` subdirectories, and a `config.json` file.

---
