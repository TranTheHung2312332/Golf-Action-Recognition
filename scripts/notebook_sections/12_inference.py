class GolfShotClassifier:
    """
    Wrapper for inference: takes video path, returns prediction.
    Supports both LSTM and ST-GCN backends.
    """

    def __init__(self, classifier_model, pose_model, model_type='stgcn', device='cuda'):
        self.classifier = classifier_model.to(device).eval()
        self.pose_model = pose_model
        self.model_type = model_type
        self.device = device

    @torch.no_grad()
    def predict_segment(self, video_path, start_time, end_time):
        """
        Predict class for a specific segment.

        Args:
            video_path: path to video file
            start_time, end_time: segment boundaries in seconds

        Returns:
            (class_name, confidence)
        """
        result = extract_keypoint_sequence(
            video_path, start_time, end_time, self.pose_model
        )

        if result is None:
            return "none", 0.0

        kpt_seq, meta = result
        kpt_seq = preprocess_sequence(kpt_seq, target_length=FIXED_LENGTH)
        kpt_tensor = torch.from_numpy(kpt_seq).float().unsqueeze(0)  # (1, T, V, C)

        if self.model_type == 'stgcn':
            x = kpt_tensor.permute(0, 3, 1, 2).to(self.device)  # (1, C, T, V)
        else:
            x = kpt_tensor.reshape(1, kpt_tensor.shape[1], -1).to(self.device)  # (1, T, V*C)

        logits = self.classifier(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

        return CLASS_NAMES[pred_idx], float(probs[pred_idx])


# Initialize classifier with best model
# Choose ST-GCN by default, fallback to LSTM
if 'stgcn_model' in dir() and stgcn_model is not None:
    best_model_for_inference = stgcn_model
    best_type = 'stgcn'
else:
    best_model_for_inference = lstm_model
    best_type = 'lstm'

classifier = GolfShotClassifier(
    best_model_for_inference, pose_model, model_type=best_type, device=str(DEVICE)
)
print(f"GolfShotClassifier ready (model={best_type})")

# Example: predict a single segment
# result, confidence = classifier.predict_segment(video_path, start_time, end_time)
# print(f"Prediction: {result}, Confidence: {confidence:.3f}")
