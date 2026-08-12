# ============================================================
# Dataset Builder for Pose v1.2
# Uses run_pose_tracking() + build_tracks_from_observations()
# instead of direct YOLO inference
# ============================================================

def extract_sequence_from_track(
    track, start_time, end_time,
    target_fps=EXTRACT_FPS,
    pre_context=PRE_CONTEXT, post_context=POST_CONTEXT,
):
    """Extract a keypoint sequence from a track dict for a labeled segment."""
    t_extract_start = max(0.0, start_time - pre_context)
    t_extract_end = end_time + post_context

    frames = track['frame_indices']
    timestamps = track['timestamps']
    kpts = track['keypoints']

    mask = (timestamps >= t_extract_start) & (timestamps <= t_extract_end)
    if not mask.any() or mask.sum() < 2:
        return None

    sel_times = timestamps[mask]
    sel_kpts = kpts[mask]

    # Resample to target FPS
    duration = float(sel_times[-1] - sel_times[0])
    n_target = max(2, int(round(duration * target_fps)))
    target_times = np.linspace(sel_times[0], sel_times[-1], n_target)

    resampled = np.zeros((n_target, NUM_KEYPOINTS, 3), dtype=np.float32)
    for k in range(NUM_KEYPOINTS):
        for c in range(3):
            resampled[:, k, c] = np.interp(
                target_times, sel_times.astype(np.float64),
                sel_kpts[:, k, c].astype(np.float64)
            )

    metadata = {
        'track_id': int(track['track_id']),
        'start_time': start_time, 'end_time': end_time,
        'extract_start': float(t_extract_start), 'extract_end': float(t_extract_end),
        'track_fps': float(track['source_fps']), 'extract_fps': target_fps,
        'num_raw_frames': int(mask.sum()), 'num_resampled': n_target,
    }
    return resampled, metadata


def build_single_dataset(
    metadata_csv,
    video_dir,
    detector,
    simcc_model,
    golfer_class,
    league_filter=None,
    cache_dir=None,
    cache_prefix="dataset",
    extract_fps=EXTRACT_FPS,
    target_length=FIXED_LENGTH,
    augment=False,
    force_reextract=False,
):
    """
    Build a dataset using the v1.2 pose pipeline.

    Args:
        league_filter: "LIV" or "US" to filter metadata by league, None = no filter
        augment: whether to apply augmentation (True for train, False for val/test)
    """
    metadata = pd.read_csv(metadata_csv).reset_index(drop=True)
    print(f"Loaded metadata: {len(metadata)} rows")

    # Clean class_name using regex
    metadata['_class_clean'] = (
        metadata['class_name'].astype(str)
        .str.extract(r'([a-zA-Z]+)')[0].str.lower()
    )
    # Clean begin/end
    metadata['begin'] = (
        metadata['begin'].astype(str)
        .str.extract(r'([0-9]*\.?[0-9]+)')[0].astype(float)
    )
    metadata['end'] = (
        metadata['end'].astype(str)
        .str.extract(r'([0-9]*\.?[0-9]+)')[0].astype(float)
    )

    # Filter swing/putt
    valid = metadata[
        metadata['_class_clean'].isin(['swing', 'putt']) &
        metadata['begin'].notna() & metadata['end'].notna()
    ].copy()

    # Optional league filter
    if league_filter is not None:
        if 'league' in valid.columns:
            valid = valid[valid['league'].astype(str).str.upper() == league_filter.upper()]
            print(f"[{cache_prefix}] Filtered by league '{league_filter}': {len(valid)} samples")
        else:
            print(f"[{cache_prefix}] WARNING: 'league' column not found, skipping filter")

    print(f"[{cache_prefix}] Valid samples: {len(valid)} (Swing: {(valid['_class_clean']=='swing').sum()}, Putt: {(valid['_class_clean']=='putt').sum()})")

    if len(valid) == 0:
        print(f"[{cache_prefix}] ERROR: No valid samples!")
        return None, [], []

    # Cache
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"preprocessed_{cache_prefix}.npz"
        cache_meta_path = cache_dir / f"metadata_{cache_prefix}.json"
        if cache_path.exists() and not force_reextract:
            print(f"[{cache_prefix}] Loading cached sequences from {cache_path}")
            data = np.load(cache_path, allow_pickle=True)
            sequences = list(zip(data['sequences'], data['labels']))
            with open(cache_meta_path, 'r') as f:
                seq_meta = json.load(f)
            dataset = GolfShotDataset(sequences, augment=augment)
            return dataset, sequences, seq_meta

    # Process videos
    unique_files = valid['file'].unique()
    sequences, seq_metadata = [], []
    not_found = 0

    for file_name in tqdm(unique_files, desc=f"[{cache_prefix}] Videos"):
        name = str(file_name).strip()
        if not name.endswith('.mp4'):
            try:
                name = f"chunk_{int(name):03d}.mp4"
            except ValueError:
                name = f"{name}.mp4"
        video_path = Path(video_dir) / name
        if not video_path.exists():
            not_found += 1
            continue

        # Run pose v1.2 pipeline
        try:
            obs = run_pose_tracking(video_path, detector, simcc_model, golfer_class)
            if obs is None or len(obs['frame_indices']) == 0:
                continue
            tracks = build_tracks_from_observations(obs)
        except Exception as e:
            print(f"  Error {video_path}: {e}")
            continue

        # Extract segments for this video
        video_rows = valid[valid['file'].astype(str).str.strip() == str(file_name).strip()]
        for _, row in video_rows.iterrows():
            class_name = str(row['_class_clean'])
            label = 0 if class_name == 'swing' else 1
            start_t = float(row['begin'])
            end_t = float(row['end'])

            # Find best track covering this segment
            best_result = None
            best_overlap = 0
            for track in tracks:
                t_start = float(track['timestamps'][0])
                t_end = float(track['timestamps'][-1])
                overlap = max(0.0, min(t_end, end_t) - max(t_start, start_t))
                if overlap > best_overlap:
                    result = extract_sequence_from_track(track, start_t, end_t)
                    if result is not None:
                        best_result = result
                        best_overlap = overlap

            if best_result is None:
                continue

            kpt_seq, meta = best_result
            kpt_seq = preprocess_sequence(kpt_seq, target_length=target_length)
            sequences.append((kpt_seq, label))
            seq_metadata.append({
                'index': len(sequences) - 1,
                'video': str(video_path), 'class': class_name, 'label': label,
                'start_time': start_t, 'end_time': end_t,
                'num_frames': int(kpt_seq.shape[0]), **meta,
            })

    print(f"[{cache_prefix}] Extracted: {len(sequences)} sequences, Not found/Failed: {not_found}")

    # Save cache
    if cache_dir is not None and len(sequences) > 0:
        seq_arrays = np.array([s[0] for s in sequences], dtype=np.float32)
        labels_array = np.array([s[1] for s in sequences], dtype=np.int64)
        np.savez_compressed(cache_path, sequences=seq_arrays, labels=labels_array)
        with open(cache_meta_path, 'w') as f:
            json.dump(seq_metadata, f, indent=2, ensure_ascii=False)
        print(f"[{cache_prefix}] Saved cache to {cache_path}")

    dataset = GolfShotDataset(sequences, augment=augment)
    return dataset, sequences, seq_metadata
