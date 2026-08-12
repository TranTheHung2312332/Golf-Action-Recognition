# ============================================================
# Build Dataset & Train (v1.2)
# ============================================================

# Load pose v1.2 pipeline
detector, simcc_model, golfer_class = load_pose_v1_2()

# 1. Build TRAIN dataset (Giai LIV)
print("--- BUILDING TRAIN DATASET (LIV) ---")
train_dataset, train_seqs, train_meta = build_single_dataset(
    metadata_csv=METADATA_CSV,
    video_dir=TRAIN_VIDEO_DIR,
    detector=detector,
    simcc_model=simcc_model,
    golfer_class=golfer_class,
    league_filter="LIV",
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    cache_prefix="train_liv",
    augment=True
)

# 2. Build VAL dataset (Giai US)
print("\n--- BUILDING VAL DATASET (US) ---")
val_dataset, val_seqs, val_meta = build_single_dataset(
    metadata_csv=METADATA_CSV,
    video_dir=VAL_VIDEO_DIR,
    detector=detector,
    simcc_model=simcc_model,
    golfer_class=golfer_class,
    league_filter="US",
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    cache_prefix="val_us",
    augment=False
)

if train_dataset is None or val_dataset is None:
    print("ERROR: Khong the tao DataLoaders do dataset trong.")
else:
    # Tinh class weights cho Focal Loss
    train_labels = [s[1] for s in train_seqs]
    class_counts = np.bincount(train_labels, minlength=len(CLASS_NAMES))
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * len(CLASS_NAMES)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    val_counts = np.bincount([s[1] for s in val_seqs], minlength=len(CLASS_NAMES))

    print(f"\nClass distribution - Train: {dict(zip(CLASS_NAMES, class_counts))}")
    print(f"Class distribution - Val:   {dict(zip(CLASS_NAMES, val_counts))}")
    print(f"Class weights: {class_weights.tolist()}")

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"DataLoader ready: {len(train_loader)} train batches, {len(val_loader)} val batches")
