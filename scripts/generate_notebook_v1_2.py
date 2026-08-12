"""
Generate swing_putt_classifier_v1_2.ipynb
Using pose v1.2: SimCC 2-stage + tracking
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SECTIONS = Path(__file__).parent / "notebook_sections"
SECTIONS_V12 = Path(__file__).parent / "notebook_sections_v1_2"
OUTPUT = ROOT / "notebooks" / "swing_putt_classifier_v1_2.ipynb"


def code(src):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": [l + "\n" for l in src.rstrip().split("\n")]}


def md(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in src.rstrip().split("\n")]}


def read(path):
    return Path(path).read_text(encoding="utf-8")


cells = []

# ---- Title ----
cells.append(md("""# Golf Shot Classification: Swing vs Putt (Pose v1.2)
## Skeleton-Based Action Recognition with LSTM + ST-GCN

**Pose pipeline:** YOLO26n-pose v1 (detector) + SimCC20 (pose) + ByteTrack (tracking)
**Keypoints:** 20 (17 COCO + club_head, club_tail, ball)
**Pipeline:**
1. Run pose v1.2 tracking on videos -> tracks
2. Extract & preprocess keypoint sequences from tracks
3. Train LSTM+Attention (baseline) and ST-GCN 4-block (main)
4. Evaluate on validation + test set"""))

# ---- Section 1 ----
cells.append(md("## 1. Install & Mount Drive"))
cells.append(code("!pip install -q ultralytics==8.4.96 lap==0.5.13 torch torchvision torchaudio"))
cells.append(code("""from google.colab import drive
drive.mount("/content/drive")"""))

# ---- Imports ----
cells.append(code(read(SECTIONS / "01_imports.py") + "\nimport torchvision"))

# ---- Section 2: Config (v1.2) ----
cells.append(md("## 2. Configuration (Pose v1.2)"))
cells.append(code(read(SECTIONS_V12 / "02_config.py")))

# ---- Section 3: Load Pose v1.2 (SimCC) ----
cells.append(md("""## 3. Pose v1.2 Pipeline

Two-stage: YOLO detector -> ByteTrack -> SimCC20 pose.
Includes: SimCC model definition, decode helpers, tracking, tracklet stitching."""))
cells.append(code(read(SECTIONS_V12 / "03_pose_pipeline.py")))

# ---- Section 4: Dataset (using v1.2 tracks) ----
cells.append(md("## 4. Dataset Builder for Pose v1.2"))
cells.append(code(read(SECTIONS_V12 / "04_dataset.py")))

# ---- Section 5: Preprocessing ----
cells.append(md("""## 5. Preprocessing & Normalization

- Center: mid-hip | Scale: shoulder width
- Interpolation: fill missing frames | Pad/Trim -> T=64"""))
cells.append(code(read(SECTIONS / "05_preprocessing.py")))

# ---- Section 6: Augmentation ----
cells.append(md("## 6. Data Augmentation"))
cells.append(code(read(SECTIONS / "06_augmentation.py")))

# ---- Section 7: Dataset Class ----
cells.append(md("## 7. Dataset Class"))
cells.append(code(read(SECTIONS / "07_dataset.py")))

# ---- Section 8a: LSTM ----
cells.append(md("""## 8. Models
### 8a. LSTM + Multi-head Self-Attention (Baseline)"""))
cells.append(code(read(SECTIONS / "08a_lstm_model.py")))

# ---- Section 8b: ST-GCN (20-node) ----
cells.append(md("""### 8b. ST-GCN (Spatial Temporal Graph Convolutional Network) — 20 Keypoints

Based on Yan et al. (2018). Graph includes golf-specific edges: wrists -> club_head -> club_tail -> ball."""))
cells.append(code(read(SECTIONS_V12 / "08b_stgcn.py")))

# ---- Section 9: Training ----
cells.append(md("## 9. Training"))
cells.append(code(read(SECTIONS / "09_training.py")))

# ---- Section 10: Build & Train ----
cells.append(md("## 10. Build Dataset & Train"))
cells.append(code(read(SECTIONS_V12 / "10_build_and_train.py")))

# ---- Section 11: Evaluation ----
cells.append(md("## 11. Evaluation & Comparison"))
cells.append(code(read(SECTIONS / "11_evaluation.py")))

# ---- Section 12: Inference ----
cells.append(md("## 12. Inference Pipeline"))
cells.append(code(read(SECTIONS / "12_inference.py")))

# ---- Section 13: t-SNE ----
cells.append(md("## 13. t-SNE Visualization"))
cells.append(code(read(SECTIONS / "13_tsne.py")))

# ---- Section 14: Final Report ----
cells.append(md("## 14. Final Report"))
cells.append(code(read(SECTIONS / "14_report.py")))

# ---- Section 15: Manual Inspection (Random Videos) ----
cells.append(md("""## 15. Manual Inspection — Random Video Check

Extract keypoints from 5 random test videos and visualize to verify pose quality."""))
TMP_REF = Path(__file__).parent / "tmp_ref"
cells.append(code(read(TMP_REF / "ref_cell_25.py")))

# ---- Section 16: Test Evaluation ----
cells.append(md("""## 16. Test Evaluation

Chay sau khi da train xong. Danh gia tren tap test doc lap."""))
cells.append(code(read(TMP_REF / "ref_cell_34.py")))

# ---- Build notebook ----
nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
    "colab": {"provenance": []}},
    "nbformat": 4, "nbformat_minor": 4}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Notebook written to {OUTPUT}")
print(f"Total cells: {len(cells)}")
