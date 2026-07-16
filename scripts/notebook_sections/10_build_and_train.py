# Build datasets from metadata
print("Building datasets from metadata...")
data = build_datasets_from_metadata(
    metadata_csv=METADATA_CSV,
    video_dir=VIDEO_DIR,
    pose_model=pose_model,
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    extract_fps=EXTRACT_FPS,
    target_length=FIXED_LENGTH,
    val_split=0.2,
    force_reextract=False,
)

if data is None:
    print("="*60)
    print("CANNOT PROCEED: Failed to build datasets.")
    print("Please check the error messages above.")
    print("Common fixes:")
    print("  1. Verify METADATA_CSV points to the correct CSV file")
    print("  2. Verify the CSV has 'class_name', 'file', 'begin', 'end' columns")
    print("  3. Verify class_name contains 'swing' and 'putt' values")
    print("  4. Try printing the CSV: metadata = pd.read_csv(METADATA_CSV); print(metadata.head())")
    print("="*60)
else:
    train_dataset = data['train_dataset']
    val_dataset = data['val_dataset']
    class_weights = data['class_weights']

    if train_dataset is None or val_dataset is None:
        print("ERROR: Empty datasets. Cannot create DataLoaders.")
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        print(f"DataLoader ready: {len(train_loader)} train batches, {len(val_loader)} val batches")
