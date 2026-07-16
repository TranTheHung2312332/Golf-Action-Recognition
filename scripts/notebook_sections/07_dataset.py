class GolfShotDataset(Dataset):
    """
    Dataset for preprocessed keypoint sequences.
    Supports caching sequences to disk to avoid re-extraction.
    """

    def __init__(self, sequences, augment=False):
        """
        Args:
            sequences: list of (kpt_seq, label_idx)
            augment: enable augmentation during training
        """
        self.sequences = sequences
        self.augment = augment
        self.augmenter = KeypointAugmentation() if augment else None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        kpt_seq, label = self.sequences[idx]

        if self.augment and self.augmenter is not None:
            kpt_seq = self.augmenter(kpt_seq)

        # Convert to tensor: (T, V, C)
        kpt_tensor = torch.from_numpy(kpt_seq).float()
        label_tensor = torch.tensor(label, dtype=torch.long)

        return {
            # Raw format: (T, V, C)
            "keypoints": kpt_tensor,
            # ST-GCN format: (C, T, V)
            "keypoints_stgcn": kpt_tensor.permute(2, 0, 1),
            # LSTM format: (T, V*C)
            "keypoints_lstm": kpt_tensor.reshape(kpt_tensor.shape[0], -1),
            "label": label_tensor,
        }


def build_datasets_from_metadata(
    metadata_csv,
    video_dir,
    pose_model,
    cache_dir=None,
    extract_fps=EXTRACT_FPS,
    target_length=FIXED_LENGTH,
    val_split=0.2,
    force_reextract=False,
):
    """
    Read metadata CSV, extract keypoint sequences, preprocess, split train/val.

    Metadata CSV columns: file, class_name, begin, end
    """
    metadata = pd.read_csv(metadata_csv).reset_index(drop=True)
    print(f"Loaded metadata: {len(metadata)} rows")
    print(f"Columns: {list(metadata.columns)}")

    # Debug: show unique class_name values
    if "class_name" in metadata.columns:
        raw_classes = metadata["class_name"].astype(str).str.strip()
        print(f"Unique class_name values: {sorted(raw_classes.unique())}")
        print(f"Value counts:")
        for val, cnt in raw_classes.value_counts().items():
            print(f"  '{val}': {cnt}")
    else:
        print("WARNING: 'class_name' column not found!")
        print(f"First 3 rows:\n{metadata.head(3).to_string()}")
        return None

    # Filter: only swing and putt (exclude 'none')
    # Strip whitespace and normalize
    metadata["_class_clean"] = metadata["class_name"].astype(str).str.strip().str.lower()
    valid = metadata[metadata["_class_clean"].isin(["swing", "putt"])].copy()
    print(f"Swing + Putt samples: {len(valid)}")
    print(f"  Swing: {(valid['_class_clean'] == 'swing').sum()}")
    print(f"  Putt: {(valid['_class_clean'] == 'putt').sum()}")

    if len(valid) == 0:
        print("ERROR: No swing or putt samples found in metadata.")
        print("Please check that the METADATA_CSV path is correct and contains swing/putt labels.")
        print(f"Current METADATA_CSV: {metadata_csv}")
        return None

    # Skip 'none' class rows
    # (already filtered by the isin check above)

    # Check cache
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "preprocessed_sequences.npz"
        cache_meta_path = cache_dir / "sequence_metadata.json"

        if cache_path.exists() and not force_reextract:
            print(f"Loading cached sequences from {cache_path}")
            data = np.load(cache_path, allow_pickle=True)
            sequences = list(zip(data["sequences"], data["labels"]))
            with open(cache_meta_path, 'r') as f:
                seq_meta = json.load(f)
            return _split_and_create_dataloaders(sequences, seq_meta, val_split)

    # Extract sequences
    sequences = []
    seq_metadata = []
    failed = 0

    for idx, row in tqdm(valid.iterrows(), total=len(valid), desc="Extracting keypoints"):
        file_name = str(row["file"]).strip()
        # Normalize filename
        if not file_name.endswith(".mp4"):
            try:
                file_name = f"chunk_{int(file_name):03d}.mp4"
            except ValueError:
                file_name = f"{file_name}.mp4"

        video_path = Path(video_dir) / file_name
        if not video_path.exists():
            print(f"  Missing video: {video_path}")
            failed += 1
            continue

        start_time = float(row["begin"])
        end_time = float(row["end"])
        class_name = str(row["class_name"]).strip().lower()
        label = 0 if class_name == "swing" else 1  # swing=0, putt=1

        result = extract_keypoint_sequence(
            video_path, start_time, end_time, pose_model, extract_fps=extract_fps
        )

        if result is None:
            failed += 1
            continue

        kpt_seq, meta = result
        kpt_seq = preprocess_sequence(kpt_seq, target_length=target_length)

        sequences.append((kpt_seq, label))
        seq_metadata.append({
            "index": len(sequences) - 1,
            "video": str(video_path),
            "class": class_name,
            "label": label,
            "start_time": start_time,
            "end_time": end_time,
            "num_frames": int(kpt_seq.shape[0]),
        })

    print(f"Extracted: {len(sequences)} sequences, Failed: {failed}")

    # Save cache
    if cache_dir is not None and len(sequences) > 0:
        seq_arrays = np.array([s[0] for s in sequences], dtype=np.float32)
        labels_array = np.array([s[1] for s in sequences], dtype=np.int64)
        np.savez_compressed(cache_path, sequences=seq_arrays, labels=labels_array)
        with open(cache_meta_path, 'w') as f:
            json.dump(seq_metadata, f, indent=2, ensure_ascii=False)
        print(f"Saved cache to {cache_path}")

    return _split_and_create_dataloaders(sequences, seq_metadata, val_split)


def _split_and_create_dataloaders(sequences, seq_metadata, val_split=0.2):
    """Split into train/val stratified by class."""
    if len(sequences) == 0:
        print("WARNING: 0 sequences available. Returning empty datasets.")
        return {
            "train_dataset": None,
            "val_dataset": None,
            "class_weights": None,
            "train_indices": [],
            "val_indices": [],
            "metadata": seq_metadata,
        }

    labels = [s[1] for s in sequences]

    # Stratified split (only if we have enough samples)
    if len(sequences) < 3 or len(set(labels)) < 2:
        # Simple random split
        n_train = max(1, int(len(sequences) * (1 - val_split)))
        indices = list(range(len(sequences)))
        random.Random(SEED).shuffle(indices)
        train_idx = np.array(indices[:n_train])
        val_idx = np.array(indices[n_train:])
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=SEED)
        train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))

    train_seqs = [sequences[i] for i in train_idx]
    val_seqs = [sequences[i] for i in val_idx]

    train_dataset = GolfShotDataset(train_seqs, augment=True)
    val_dataset = GolfShotDataset(val_seqs, augment=False)

    # Compute class weights for balanced loss
    train_labels = [s[1] for s in train_seqs]
    class_counts = np.bincount(train_labels, minlength=len(CLASS_NAMES))
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * len(CLASS_NAMES)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    print(f"Class distribution - Train: {dict(zip(CLASS_NAMES, class_counts))}")
    val_counts = np.bincount([s[1] for s in val_seqs], minlength=len(CLASS_NAMES))
    print(f"Class distribution - Val: {dict(zip(CLASS_NAMES, val_counts))}")
    print(f"Class weights: {class_weights.tolist()}")

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "class_weights": class_weights,
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "metadata": seq_metadata,
    }
