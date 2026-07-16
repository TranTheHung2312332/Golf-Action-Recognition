class KeypointAugmentation:
    """
    Data augmentation for keypoint sequences.
    All transformations preserve spatial structure.
    """

    def __init__(
        self,
        flip_prob=0.5,
        rotation_range=10.0,       # degrees
        noise_std=0.02,
        scale_range=(0.9, 1.1),
        temporal_crop_range=(0.8, 1.0),
    ):
        self.flip_prob = flip_prob
        self.rotation_range = math.radians(rotation_range)
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.temporal_crop_range = temporal_crop_range

        # Symmetric keypoint pairs for horizontal flip
        self.symmetric_pairs = [
            (L_EYE, R_EYE), (L_EAR, R_EAR),
            (L_SHOULDER, R_SHOULDER), (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST),
            (L_HIP, R_HIP), (L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE),
        ]

    def __call__(self, kpt_seq):
        """
        Args:
            kpt_seq: (T, K, 3) -- already normalized, centered at mid-hip
        Returns:
            augmented: (T, K, 3)
        """
        T, K, C = kpt_seq.shape
        aug = kpt_seq.copy()
        xy = aug[:, :, :2]  # (T, K, 2)
        conf = aug[:, :, 2]

        # 1. Random horizontal flip
        if random.random() < self.flip_prob:
            xy[:, :, 0] = -xy[:, :, 0]  # flip x
            # Swap symmetric pairs
            for left, right in self.symmetric_pairs:
                if left < K and right < K:
                    xy[:, [left, right]] = xy[:, [right, left]]
                    conf[:, [left, right]] = conf[:, [right, left]]

        # 2. Random rotation around y-axis (origin at mid-hip)
        angle = random.uniform(-self.rotation_range, self.rotation_range)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        xy_flat = xy.reshape(-1, 2)  # (T*K, 2)
        xy_flat = xy_flat @ rot_mat.T
        xy = xy_flat.reshape(T, K, 2)

        # 3. Random scale
        scale = random.uniform(*self.scale_range)
        xy *= scale

        # 4. Gaussian noise (only on visible keypoints)
        noise_mask = conf > 0.1
        noise = np.random.randn(T, K, 2).astype(np.float32) * self.noise_std
        xy[noise_mask] += noise[noise_mask]

        # 5. Random temporal crop + resize to fixed length
        crop_ratio = random.uniform(*self.temporal_crop_range)
        crop_len = max(2, int(T * crop_ratio))
        crop_start = random.randint(0, T - crop_len)

        cropped_xy = xy[crop_start:crop_start + crop_len]
        cropped_conf = conf[crop_start:crop_start + crop_len]

        # Resize via linear interpolation
        old_indices = np.linspace(0, crop_len - 1, crop_len)
        new_indices = np.linspace(0, crop_len - 1, T)
        for k in range(K):
            for c in range(2):
                aug[:, k, c] = np.interp(new_indices, old_indices, cropped_xy[:, k, c])
            aug[:, k, 2] = np.interp(new_indices, old_indices, cropped_conf[:, k])

        return aug


test_aug = KeypointAugmentation()
print("KeypointAugmentation ready")
