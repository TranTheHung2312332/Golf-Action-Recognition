def load_pose_model():
    """Load YOLO pose model, prefer fine-tuned model."""
    if POSE_MODEL_PATH.exists():
        model = YOLO(str(POSE_MODEL_PATH))
        print(f"Loaded fine-tuned model: {POSE_MODEL_PATH}")
    else:
        print(f"Fine-tuned model not found at {POSE_MODEL_PATH}")
        model = YOLO(POSE_MODEL_NAME)
        print(f"Loaded base model: {POSE_MODEL_NAME}")
    return model

pose_model = load_pose_model()
