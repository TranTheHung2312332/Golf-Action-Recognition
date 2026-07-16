def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "n_frames": n_frames, "W": W, "H": H}


def extract_keypoint_sequence(
    video_path,
    start_time,
    end_time,
    model,
    extract_fps=EXTRACT_FPS,
    pre_context=PRE_CONTEXT,
    post_context=POST_CONTEXT,
    pose_conf=POSE_CONF,
    pose_imgsz=POSE_IMGSZ,
    num_keypoints=NUM_KEYPOINTS,
):
    """
    Extract keypoint sequence from a video segment.

    Args:
        video_path: path to video file
        start_time, end_time: segment boundaries in seconds
        model: YOLO pose model
        extract_fps: frames per second to extract
        pre_context, post_context: seconds to expand the segment
        pose_conf: confidence threshold for YOLO
        pose_imgsz: image size for YOLO inference
        num_keypoints: number of keypoints to extract

    Returns:
        (kpt_seq, metadata) or None if extraction failed
        kpt_seq: np.ndarray shape (T, num_keypoints, 3) -- x, y, confidence
    """
    info = get_video_info(video_path)
    fps = info["fps"]
    W, H = info["W"], info["H"]

    # Expand segment boundaries
    extract_start = max(0.0, start_time - pre_context)
    extract_end = min(info["n_frames"] / fps, end_time + post_context)

    # Ensure minimum segment length
    if extract_end - extract_start < 0.2:
        mid = (extract_start + extract_end) / 2
        extract_start = max(0.0, mid - 0.5)
        extract_end = min(info["n_frames"] / fps, mid + 0.5)

    extract_step = max(1, int(round(fps / extract_fps)))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    sequences = []  # list of (frame_idx, time, kxy, kconf, box)
    prev_box = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = frame_idx / fps
        if t < extract_start:
            frame_idx += 1
            continue
        if t > extract_end:
            break

        if frame_idx % extract_step != 0:
            frame_idx += 1
            continue

        # YOLO pose inference
        results = model.predict(frame, imgsz=pose_imgsz, conf=pose_conf, verbose=False)
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            sequences.append((frame_idx, t, None, None, None))
            prev_box = None
            frame_idx += 1
            continue

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        det_confs = result.boxes.conf.cpu().numpy().astype(np.float32)

        if result.keypoints is None or result.keypoints.xy is None:
            sequences.append((frame_idx, t, None, None, None))
            prev_box = None
            frame_idx += 1
            continue

        kxy_full = result.keypoints.xy.cpu().numpy().astype(np.float32)
        kconf_full = result.keypoints.conf.cpu().numpy().astype(np.float32)

        # Pad if model has fewer keypoints than expected
        if kxy_full.shape[1] < num_keypoints:
            pad_k = num_keypoints - kxy_full.shape[1]
            kxy_full = np.pad(kxy_full, ((0, 0), (0, pad_k), (0, 0)), mode='constant')
            kconf_full = np.pad(kconf_full, ((0, 0), (0, pad_k)), mode='constant')

        # Select best person: prefer closest to previous box
        if len(boxes) == 1:
            best_idx = 0
        elif prev_box is not None:
            bx1, by1, bx2, by2 = prev_box
            best_idx = 0
            best_iou = -1
            for i in range(len(boxes)):
                ix1, iy1, ix2, iy2 = boxes[i]
                inter = max(0, min(bx2, ix2) - max(bx1, ix1)) * max(0, min(by2, iy2) - max(by1, iy1))
                area1 = (bx2 - bx1) * (by2 - by1)
                area2 = (ix2 - ix1) * (iy2 - iy1)
                union = max(1e-6, area1 + area2 - inter)
                iou_val = inter / union
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_idx = i
        else:
            best_idx = int(np.argmax(det_confs))

        kxy = kxy_full[best_idx][:num_keypoints]
        kconf = kconf_full[best_idx][:num_keypoints]
        box = boxes[best_idx]
        prev_box = box

        sequences.append((frame_idx, t, kxy, kconf, box))
        frame_idx += 1

    cap.release()

    if len(sequences) == 0:
        return None

    # Convert to array (T, K, 3)
    T = len(sequences)
    kpt_seq = np.zeros((T, num_keypoints, 3), dtype=np.float32)
    frames_arr = np.zeros(T, dtype=np.int32)
    times_arr = np.zeros(T, dtype=np.float32)
    boxes_arr = np.zeros((T, 4), dtype=np.float32)

    for i, (fi, ti, kxy, kconf, box) in enumerate(sequences):
        frames_arr[i] = fi
        times_arr[i] = ti
        if kxy is not None and kconf is not None:
            kpt_seq[i, :, 0] = kxy[:num_keypoints, 0]  # x
            kpt_seq[i, :, 1] = kxy[:num_keypoints, 1]  # y
            kpt_seq[i, :, 2] = kconf[:num_keypoints]     # confidence
        if box is not None:
            boxes_arr[i] = box

    metadata = {
        "video_path": str(video_path),
        "start_time": start_time,
        "end_time": end_time,
        "extract_start": extract_start,
        "extract_end": extract_end,
        "fps": fps,
        "extract_fps": extract_fps,
        "extract_step": extract_step,
        "num_extracted": T,
        "frames": frames_arr.tolist(),
        "times": times_arr.tolist(),
    }

    return kpt_seq, metadata
