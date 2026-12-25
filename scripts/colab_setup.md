# Google Colab Setup — ResNet-18 Image-Level Classifier (Baseline)

Copy and paste each block below into a separate Colab cell (select **Runtime → Change runtime type → T4 GPU** first).

---

## Cell 1 — Check GPU

```python
# Confirm Colab assigned a CUDA GPU (expected: Tesla T4)
!nvidia-smi

import torch
print("PyTorch version:", torch.__version__)
print("CUDA available: ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU name:       ", torch.cuda.get_device_name(0))
```

---

## Cell 2 — Mount Google Drive

```python
# Mount Drive so you can read CASIA v2 images and save results permanently
from google.colab import drive
drive.mount("/content/drive")
```

---

## Cell 3 — Clone Repository and Enter Folder

```python
# Clone your GitHub repo into /content and move into it
!git clone https://github.com/Rakshitharakshi21/image-forgery-detection-localization.git
%cd /content/image-forgery-detection-localization
!git log -n 3 --oneline
```

---

## Cell 4 — Install Python Dependencies

```python
# Install all libraries listed in requirements.txt
!pip install -q -r requirements.txt
```

---

## Cell 5 — Point `configs/data.yaml` to Your Drive Dataset Root

```bash
# Replace the local Windows path with your Google Drive CASIA v2 folder path.
# Adjust the path below if your Drive folder is named differently.
DRIVE_ROOT="/content/drive/MyDrive/datasets/casia"
sed -i "s|^root:.*|root: \"${DRIVE_ROOT}\"|" configs/data.yaml
grep "^root:" configs/data.yaml
ls "${DRIVE_ROOT}"
```

---

## Cell 6 — Verify Metadata and Split Counts

```python
# Run scripts/verify_metadata.py if present; otherwise verify split CSV directly
import os, subprocess
from collections import Counter
import pandas as pd

if os.path.exists("scripts/verify_metadata.py"):
    subprocess.run(["python", "scripts/verify_metadata.py"], check=True)
else:
    df = pd.read_csv("data/splits/split_with_sizes.csv", keep_default_na=False)
    print("Total rows:", len(df))
    print("Duplicate paths:", int(df["path"].duplicated().sum()))
    print("Per-split counts:", dict(sorted(Counter(df["split"]).items())))
    print("Labels (0/1):", dict(sorted(Counter(df["label"].astype(int)).items())))
```

---

## Cell 7 — GPU Sanity Check (20 Batches, 1 Epoch)

```bash
# Quick end-to-end check on the T4 GPU before launching the full 20-epoch run
python scripts/train_classifier.py \
  --limit-batches 20 \
  --epochs 1 \
  --out-dir results/_colab_sanity
```

---

## Cell 8 — Full Baseline Training Run (After Sanity Check Passes)

```bash
# Full ResNet-18 baseline run (20 epochs, early stopping patience=5)
python scripts/train_classifier.py \
  --epochs 20 \
  --batch-size 8 \
  --out-dir results/baseline_resnet18
```
