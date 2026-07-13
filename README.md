# Golf Action Recognition

## Overview

**Golf Action Recognition** is a computer vision project developed as part of a graduation internship. The project is based on a real-world problem assigned by an industry partner.

The repository is used to centralize, synchronize, and maintain a consistent codebase for all members of the assigned development team.

## Project Objectives

The project focuses on two main tasks:

1. **Human pose estimation**
   - Detect and extract human body keypoints from golf videos or images.
   - Use YOLO pose estimation models provided through the Ultralytics framework.

2. **Skeleton-based action classification**
   - Use the extracted skeleton or keypoint sequences as input for action recognition.
   - Classify golf actions into two categories:
     - `swing`
     - `putt`

## Processing Pipeline

The expected workflow is:

```text
Input video or image
        |
        v
YOLO-based pose estimation
        |
        v
Skeleton/keypoint extraction
        |
        v
Feature preprocessing
        |
        v
Action classification
        |
        v
Prediction: swing or putt
```

## Technology Stack

- **Python**
- **Ultralytics**
- **YOLO Pose**

Additional libraries and tools may be added as the project evolves.

## Project Status

> **Status: Under active development and experimentation**

The current work includes:

- Evaluating pose estimation models
- Preparing and processing skeleton data
- Designing the action classification pipeline
- Conducting training and validation experiments
- Comparing model configurations and experimental results

The repository structure, commands, and model architecture may change during development.

## Getting Started

### Prerequisites

- Python 3.9 or later is recommended
- `pip`
- A virtual environment is recommended
- A CUDA-compatible GPU is recommended for model training and large-scale experiments

### Clone the Repository

```bash
git clone <repository-url>
cd action-recognition-for-golf
```

Replace `<repository-url>` with the actual repository URL.

### Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

When a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

For the current core dependency:

```bash
pip install ultralytics
```

## Usage

The exact commands depend on the current repository structure and experiment configuration.

A typical development workflow may include:

```bash
# Run pose estimation
python <pose-estimation-script>.py

# Prepare skeleton data
python <data-preprocessing-script>.py

# Train the action classification model
python <training-script>.py

# Run inference
python <inference-script>.py
```

Replace the placeholder script names with the actual filenames used in the repository.

## Suggested Project Structure

The project may be organized as follows:

```text
action-recognition-for-golf/
├── configs/              # Experiment and model configurations
├── data/                 # Dataset metadata or local data references
├── models/               # Action classification model definitions
├── scripts/              # Training, evaluation, and inference scripts
├── src/
│   ├── pose/             # YOLO pose estimation logic
│   ├── preprocessing/    # Skeleton and keypoint preprocessing
│   ├── classification/   # Action classification pipeline
│   └── utils/            # Shared utility functions
├── experiments/          # Experiment outputs and notes
├── requirements.txt
└── README.md
```

This structure is only a recommendation and can be adjusted based on the team's implementation.

## Collaboration Guidelines

To keep the codebase consistent across team members:

1. Create a separate branch for each feature or experiment.
2. Use clear and descriptive commit messages.
3. Avoid committing datasets, model weights, or large generated files unless required.
4. Document important experiment settings and results.
5. Update the README when installation steps, commands, or the repository structure change.
6. Review changes before merging them into the main development branch.

Example branch names:

```text
feature/pose-estimation
feature/skeleton-preprocessing
feature/action-classification
experiment/yolo-pose-model
fix/data-loading
```

## Experiment Documentation

Each experiment should record at least:

- Experiment name
- Date
- Dataset version
- Pose estimation model
- Classification model
- Input feature format
- Training configuration
- Evaluation metrics
- Result summary
- Notes and observations

Keeping experiment records consistent will make it easier for the team to compare approaches and reproduce results.

## Intended Use

This repository is intended for:

- Graduation internship research and development
- Internal team collaboration
- Experimental evaluation of pose-based golf action recognition
- Implementation of the problem assigned by the industry partner

It is currently not intended to be treated as a production-ready system.

## Notes

- Dataset files and trained model weights may not be included in the repository.
- Paths, configuration values, and commands should be documented before being shared among team members.
- Sensitive company information, credentials, and private datasets must not be committed to version control.