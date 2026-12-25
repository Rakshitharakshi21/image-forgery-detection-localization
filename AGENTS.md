# PROJECT
Small-region-aware joint image forgery detection and localization.
Goal: a working PyTorch project plus real, reproducible experiment results for an IEEE paper.
Research question: does multi-scale feature enhancement and/or a Focal Tversky loss improve
localization of small forged regions in a joint ResNet-50 + U-Net model?

# USERS
Two beginners with basic Python. Before writing code, explain in plain language what you are
about to do and why. Keep code simple and commented where it is not obvious.

# WORKING RULES
1. Work ONLY on the phase I name in my prompt. When it is done, summarize what you created
   and STOP. Wait for my approval before starting the next phase.
2. Never invent results, dataset statistics, or citations. Every number you report must come
   from a file you generated and can point to.
3. If something fails or is unclear, say so and ask. Do not silently work around it.
4. Do not install or add libraries that are not in requirements.txt without asking.

# TECHNICAL RULES
- Framework: PyTorch. Target: Kaggle/Colab T4 GPU (16 GB). Report measured memory, never guess.
- Default resolution 256x256. Pretrained ImageNet ResNet-50 encoder.
- One YAML config per experiment in configs/. Fixed random seeds. Save a checkpoint every epoch.
- Image and mask must always receive the same geometric transform. Resize masks with
  nearest-neighbour interpolation only.
- Augmentation is applied to training data only.
- The test set is never used for tuning or model selection. Select models on validation only.
- Pixel metrics are computed on tampered images only. Authentic images are evaluated separately
  (false-positive area, image-level AUC).
- Default threshold is 0.5. Any validation-selected threshold is reported separately.
- Add a small test or sanity check for every new component (dataset, loss, module).
- Load all images and masks with PIL only. Never apply EXIF rotation (no ImageOps.exif_transpose, no cv2.imread orientation). Masks: convert("L"), binarize at > 127.

# OUTPUT LOCATIONS
- results/ : CSV files.   figures/ : plots and overlays.   checkpoints/ : model weights.
- data/ : manifests and splits (not raw images in git).

# FOLDER STRUCTURE
configs/  data/  src/ (datasets.py, models.py, losses.py, train.py, evaluate.py, utils.py)
scripts/  results/  figures/  checkpoints/  notebooks/  tests/

# PHASES (do one at a time)
0 setup, 1 data audit and split, 2 baselines, 3 proposed modules and losses,
4 training runs, 5 test/cross-dataset/robustness, 6 figures and demo, 7 paper support.