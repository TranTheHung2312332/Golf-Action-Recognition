def normalize_keypoint_sequence(kpt_seq):
    """
    Normalize keypoint sequence:
    - Center at mid-hip
    - Scale by shoulder width
    """
    T, K, C = kpt_seq.shape
    normalized = kpt_seq.copy()

    for t in range(T):
        conf = kpt_seq[t, :, 2]

        # Mid-hip = average of left and right hip
        if conf[L_HIP] > 0.1 and conf[R_HIP] > 0.1:
            mid_hip = (kpt_seq[t, L_HIP, :2] + kpt_seq[t, R_HIP, :2]) / 2.0
        elif conf[L_HIP] > 0.1:
            mid_hip = kpt_seq[t, L_HIP, :2].copy()
        elif conf[R_HIP] > 0.1:
            mid_hip = kpt_seq[t, R_HIP, :2].copy()
        else:
            # Fallback: center of all visible keypoints
            visible = conf > 0.1
            if visible.any():
                mid_hip = kpt_seq[t, visible, :2].mean(axis=0)
            else:
                mid_hip = np.array([0.0, 0.0])

        # Shoulder width as scale reference
        if conf[L_SHOULDER] > 0.1 and conf[R_SHOULDER] > 0.1:
            shoulder_w = np.linalg.norm(
                kpt_seq[t, L_SHOULDER, :2] - kpt_seq[t, R_SHOULDER, :2]
            )
        else:
            shoulder_w = 1.0

        shoulder_w = max(shoulder_w, 1e-6)

        # Center and scale
        normalized[t, :, 0] = (kpt_seq[t, :, 0] - mid_hip[0]) / shoulder_w
        normalized[t, :, 1] = (kpt_seq[t, :, 1] - mid_hip[1]) / shoulder_w
        # Confidence is unchanged

    return normalized


def interpolate_missing_frames(kpt_seq):
    """Fill missing frames using linear interpolation."""
    T, K, C = kpt_seq.shape
    filled = kpt_seq.copy()

    for k in range(K):
        valid_mask = kpt_seq[:, k, 2] > 0.01
        if valid_mask.sum() < 2:
            continue  # not enough points to interpolate

        valid_indices = np.where(valid_mask)[0]
        for c in range(2):  # x, y
            values = kpt_seq[valid_indices, k, c]
            filled[:, k, c] = np.interp(np.arange(T), valid_indices, values)

    # Set confidence = 0.3 for interpolated frames
    was_missing = kpt_seq[:, :, 2] <= 0.01
    filled[was_missing, 2] = 0.3

    return filled


def pad_or_trim_sequence(kpt_seq, target_length=FIXED_LENGTH):
    """
    Pad or trim sequence to fixed length.
    - Shorter: symmetric pad (repeat edge frames)
    - Longer: uniform sampling
    """
    T = kpt_seq.shape[0]

    if T == target_length:
        return kpt_seq
    elif T < target_length:
        # Pad symmetrically
        pad_total = target_length - T
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(kpt_seq, ((pad_left, pad_right), (0, 0), (0, 0)), mode='edge')
    else:
        # Uniform sampling
        indices = np.linspace(0, T - 1, target_length, dtype=int)
        return kpt_seq[indices]


def preprocess_sequence(kpt_seq, target_length=FIXED_LENGTH, interpolate=True):
    """Full preprocessing pipeline for a single sequence."""
    if interpolate:
        kpt_seq = interpolate_missing_frames(kpt_seq)
    kpt_seq = normalize_keypoint_sequence(kpt_seq)
    kpt_seq = pad_or_trim_sequence(kpt_seq, target_length)
    return kpt_seq
