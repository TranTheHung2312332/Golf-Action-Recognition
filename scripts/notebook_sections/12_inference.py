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
            (class_name, confidence, timing_dict)
        """
        t_total_start = time.time()

        # Step 1: Extract keypoint sequence
        t_extract_start = time.time()
        result = extract_keypoint_sequence(
            video_path, start_time, end_time, self.pose_model
        )
        t_extract = time.time() - t_extract_start

        if result is None:
            return "none", 0.0, {"extract": t_extract, "preprocess": 0, "inference": 0, "total": time.time() - t_total_start}

        kpt_seq, meta = result

        # Step 2: Preprocess
        t_prep_start = time.time()
        kpt_seq = preprocess_sequence(kpt_seq, target_length=FIXED_LENGTH)
        kpt_tensor = torch.from_numpy(kpt_seq).float().unsqueeze(0)  # (1, T, V, C)
        t_preprocess = time.time() - t_prep_start

        # Step 3: Model inference
        t_infer_start = time.time()
        if self.model_type == 'stgcn':
            x = kpt_tensor.permute(0, 3, 1, 2).to(self.device)  # (1, C, T, V)
        else:
            x = kpt_tensor.reshape(1, kpt_tensor.shape[1], -1).to(self.device)  # (1, T, V*C)

        logits = self.classifier(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        t_inference = time.time() - t_infer_start

        t_total = time.time() - t_total_start

        timing = {
            "extract": t_extract,
            "preprocess": t_preprocess,
            "inference": t_inference,
            "total": t_total,
        }

        return CLASS_NAMES[pred_idx], float(probs[pred_idx]), timing


# Initialize classifier with best model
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


# ===== Benchmark Inference Time =====
print("\n" + "="*60)
print("INFERENCE TIME BENCHMARK")
print("="*60)

@torch.no_grad()
def benchmark_model_inference(model, dataloader, model_type, device=DEVICE, warmup=10, repeats=50):
    """Benchmark model forward pass only (no extraction)."""
    model.eval()

    # Warmup
    for i, batch in enumerate(dataloader):
        if i >= warmup:
            break
        if model_type == 'stgcn':
            _ = model(batch["keypoints_stgcn"].to(device))
        else:
            _ = model(batch["keypoints_lstm"].to(device))

    # Measure
    torch.cuda.synchronize() if 'cuda' in str(device) else None
    times = []
    for i, batch in enumerate(dataloader):
        if i >= repeats:
            break
        if model_type == 'stgcn':
            x = batch["keypoints_stgcn"].to(device)
        else:
            x = batch["keypoints_lstm"].to(device)

        t0 = time.time()
        _ = model(x)
        if 'cuda' in str(device):
            torch.cuda.synchronize()
        times.append(time.time() - t0)

    return {
        "mean_ms": np.mean(times) * 1000,
        "std_ms": np.std(times) * 1000,
        "min_ms": np.min(times) * 1000,
        "max_ms": np.max(times) * 1000,
        "batch_size": dataloader.batch_size,
    }


# Benchmark cả 2 model
inference_results = {}

if 'val_loader' in dir() and val_loader is not None:
    for model, name, _ in models_to_eval:
        stats = benchmark_model_inference(model, val_loader, name)
        inference_results[name] = stats
        per_sample = stats["mean_ms"] / stats["batch_size"]
        print(f"\n{name.upper()} (batch_size={stats['batch_size']}):")
        print(f"  Batch:  {stats['mean_ms']:.2f} ± {stats['std_ms']:.2f} ms")
        print(f"  Per sample: {per_sample:.2f} ms")
        print(f"  Range: [{stats['min_ms']:.2f}, {stats['max_ms']:.2f}] ms")

    # YOLO extraction time estimate (from section 2 config)
    print(f"\nYOLO Pose Extraction (estimated):")
    print(f"  ~12 ms/frame × ~64 frames = ~768 ms per segment (T4 GPU)")
    print(f"\nEnd-to-end per segment (estimated):")
    for name, stats in inference_results.items():
        per_sample = stats["mean_ms"] / stats["batch_size"]
        total_est = 768 + per_sample
        print(f"  {name.upper()}: ~{total_est:.0f} ms (extract ~768ms + model {per_sample:.1f}ms)")
else:
    print("val_loader not available. Run Section 10 first.")
