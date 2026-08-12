# 1. Build TRAIN dataset (Giải LIV)
print("--- BUILDING TRAIN DATASET (LIV) ---")
train_dataset, train_seqs, train_meta = build_single_dataset(
    metadata_csv=METADATA_CSV,         # Dùng chung file train_ds.csv
    video_dir=TRAIN_VIDEO_DIR,
    pose_model=pose_model,
    league_filter="LIV",               # Lọc riêng LIV
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    cache_prefix="train_liv",
    augment=True
)

# 2. Build VAL dataset (Giải US)
print("\n--- BUILDING VAL DATASET (US) ---")
val_dataset, val_seqs, val_meta = build_single_dataset(
    metadata_csv=METADATA_CSV,         # Dùng chung file train_ds.csv
    video_dir=VAL_VIDEO_DIR,
    pose_model=pose_model,
    league_filter="US",                # Lọc riêng US
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    cache_prefix="val_us",
    augment=False
)

if train_dataset is None or val_dataset is None:
    print("ERROR: Không thể tạo DataLoaders do dataset trống.")
else:
    # Tính class weights cho Focal Loss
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