"""
Generate swing_putt_classifier.ipynb notebook.
Usage: python scripts/generate_notebook.py

Reads Python source snippets from scripts/notebook_sections/
and assembles them into a Jupyter notebook.
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SECTIONS_DIR = Path(__file__).parent / "notebook_sections"
OUTPUT_PATH = ROOT / "notebooks" / "swing_putt_classifier.ipynb"


def code_cell(source):
    """Create a code cell from a string."""
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [line + "\n" for line in source.rstrip().split("\n")]
    }


def md_cell(source):
    """Create a markdown cell from a string."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.rstrip().split("\n")]
    }


def read_section(name):
    """Read a Python source section from file."""
    path = SECTIONS_DIR / name
    if path.exists():
        return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Section not found: {path}")


def build_notebook():
    cells = []

    # ---- Title ----
    cells.append(md_cell("""# Golf Shot Classification: Swing vs Putt
## Skeleton-Based Action Recognition with LSTM + ST-GCN

Pipeline:
1. Extract keypoint sequences from video segments (YOLO fine-tuned)
2. Preprocess: normalize, pad/trim to fixed length, augment
3. Train 2 models: LSTM+Attention (baseline) and ST-GCN (main)
4. Evaluate + compare"""))

    # ---- Section 1: Setup ----
    cells.append(md_cell("## 1. Install & Mount Drive"))
    cells.append(code_cell("!pip install -q ultralytics torch torchvision torchaudio"))
    cells.append(code_cell("""from google.colab import drive
drive.mount("/content/drive")"""))
    cells.append(code_cell(read_section("01_imports.py")))

    # ---- Section 2: Config ----
    cells.append(md_cell("## 2. Configuration"))
    cells.append(code_cell(read_section("02_config.py")))

    # ---- Section 3: Load YOLO ----
    cells.append(md_cell("## 3. Load YOLO Pose Model"))
    cells.append(code_cell(read_section("03_load_yolo.py")))

    # ---- Section 4: Keypoint Extraction ----
    cells.append(md_cell("""## 4. Extract Keypoint Sequence from Video Segment

Reads video, extracts keypoints at dense FPS in [start - 0.5s, end + 0.5s],
with simple tracking for consistent person ID."""))

    cells.append(code_cell(read_section("04_keypoint_extraction.py")))

    # ---- Section 5: Preprocessing ----
    cells.append(md_cell("""## 5. Preprocessing & Normalization

- Center: translate origin to mid-hip
- Scale: divide by shoulder width
- Interpolation: fill missing frames
- Pad/Trim to fixed length T=64"""))

    cells.append(code_cell(read_section("05_preprocessing.py")))

    # ---- Section 6: Augmentation ----
    cells.append(md_cell("## 6. Data Augmentation"))
    cells.append(code_cell(read_section("06_augmentation.py")))

    # ---- Section 7: Dataset ----
    cells.append(md_cell("## 7. Dataset Class"))
    cells.append(code_cell(read_section("07_dataset.py")))

    # ---- Section 8a: LSTM Model ----
    cells.append(md_cell("""## 8. Models

### 8a. LSTM + Multi-head Self-Attention (Baseline)"""))

    cells.append(code_cell(read_section("08a_lstm_model.py")))

    # ---- Section 8b: ST-GCN Model ----
    cells.append(md_cell("""### 8b. ST-GCN (Spatial Temporal Graph Convolutional Network)

Based on: "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition" (Yan et al., 2018)"""))

    cells.append(code_cell(read_section("08b_stgcn_model.py")))

    # ---- Section 9: Training ----
    cells.append(md_cell("## 9. Training"))
    cells.append(code_cell(read_section("09_training.py")))

    # ---- Section 10: Build & Train ----
    cells.append(md_cell("## 10. Build Dataset & Train"))
    cells.append(code_cell(read_section("10_build_and_train.py")))

    # ---- Section 11: Evaluation ----
    cells.append(md_cell("## 11. Evaluation & Comparison"))
    cells.append(code_cell(read_section("11_evaluation.py")))

    # ---- Section 12: Inference ----
    cells.append(md_cell("""## 12. Inference Pipeline

End-to-end: video -> predict swing / putt"""))

    cells.append(code_cell(read_section("12_inference.py")))

    # ---- Section 13: t-SNE ----
    cells.append(md_cell("""## 13. t-SNE Visualization

Visualize model embeddings to check swing/putt separation."""))

    cells.append(code_cell(read_section("13_tsne.py")))

    # ---- Section 14: Report ----
    cells.append(md_cell("## 14. Final Report"))
    cells.append(code_cell(read_section("14_report.py")))

    # ---- Assemble notebook ----
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            },
            "colab": {"provenance": []}
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)

    print(f"Notebook written to {OUTPUT_PATH}")
    print(f"Total cells: {len(cells)}")


if __name__ == "__main__":
    build_notebook()
