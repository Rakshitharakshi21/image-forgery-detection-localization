# Small-Region-Aware Joint Image Forgery Detection and Localization

## Project goal

This project studies whether **multi-scale feature enhancement** and/or a **Focal Tversky loss** improve the localization of small forged regions in a joint ResNet-50 + U-Net model for image forgery detection and localization.

The goal is a working, reproducible PyTorch codebase producing real experiment results for an IEEE paper.

## Setup

1. Create and activate a Python virtual environment (or use a Kaggle/Colab T4 GPU notebook).
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Verify that random seeding works:
   ```bash
   python tests/test_seed.py
   ```

## Data

_To be completed in Phase 1 (data audit and split)._

Raw datasets are not stored in Git. Only dataset manifests and train/validation/test split files will be kept in `data/`.

## Experiments

_To be completed in Phases 2–4 (baselines, proposed modules/losses, and training runs)._

Each experiment will have its own YAML configuration file in `configs/` with a fixed random seed.

## Results

_To be completed in Phases 4–6 (evaluation, cross-dataset tests, robustness tests, and figures)._

CSV result tables will be saved in `results/`, and plots and visual overlays will be saved in `figures/`.

## Reproducing

_To be completed once training and evaluation scripts are implemented._

Instructions will document exact commands, configs, seeds, and measured GPU memory usage.
