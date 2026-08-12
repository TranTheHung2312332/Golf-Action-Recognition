# ============================================================
# Pose v1.2 Pipeline: SimCC 2-stage Pose Estimation + Tracking
# ============================================================

# ---- SimCC Model (from pose_v1_2_training) ----

class SimCCPose20(nn.Module):
    """SimCC pose model with ResNet18 backbone + Transformer mixer."""
    def __init__(self):
        super().__init__()
        base = torchvision.models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.kpt_conv = nn.Conv2d(512, NUM_KEYPOINTS, 1)
        token_count = (SIMCC_INPUT_H // 32) * (SIMCC_INPUT_W // 32)
        self.token_proj = nn.Sequential(
            nn.Linear(token_count, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=512,
            dropout=0, activation='gelu', batch_first=True,
        )
        self.mixer = nn.TransformerEncoder(layer, num_layers=2)
        self.x_head = nn.Linear(256, SIMCC_X_BINS)
        self.y_head = nn.Linear(256, SIMCC_Y_BINS)

    def forward(self, images):
        tokens = self.kpt_conv(self.backbone(images)).flatten(2)
        tokens = self.mixer(self.token_proj(tokens))
        return self.x_head(tokens), self.y_head(tokens)


# ---- SimCC decode & crop helpers ----

def decode_simcc(x_logits, y_logits):
    prob_x = F.softmax(x_logits, dim=-1)
    prob_y = F.softmax(y_logits, dim=-1)
    score_x, idx_x = prob_x.max(dim=-1)
    score_y, idx_y = prob_y.max(dim=-1)
    coords = torch.stack([idx_x.float() / SIMCC_SPLIT_RATIO, idx_y.float() / SIMCC_SPLIT_RATIO], dim=-1)
    scores = torch.sqrt(score_x * score_y)
    return coords, scores


def expand_pose_box(box):
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max((x2 - x1) * SIMCC_CROP_FACTOR, 2.0)
    h = max((y2 - y1) * SIMCC_CROP_FACTOR, 2.0)
    ratio = SIMCC_INPUT_W / SIMCC_INPUT_H
    if w / h > ratio:
        h = w / ratio
    else:
        w = h * ratio
    return np.asarray([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dtype=np.float32)


def make_pose_crop(rgb, box):
    x1, y1, x2, y2 = map(float, box)
    sx, sy = SIMCC_INPUT_W / (x2 - x1), SIMCC_INPUT_H / (y2 - y1)
    M = np.asarray([[sx, 0, -x1 * sx], [0, sy, -y1 * sy]], dtype=np.float32)
    crop = cv2.warpAffine(rgb, M, (SIMCC_INPUT_W, SIMCC_INPUT_H),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    crop = (crop.astype(np.float32) / 255.0 - SIMCC_MEAN) / SIMCC_STD
    return np.ascontiguousarray(crop.transpose(2, 0, 1))


def pose_to_image(points, box):
    x1, y1, x2, y2 = map(float, box)
    points = points.copy().astype(np.float32)
    points[:, 0] = x1 + points[:, 0] * (x2 - x1) / SIMCC_INPUT_W
    points[:, 1] = y1 + points[:, 1] * (y2 - y1) / SIMCC_INPUT_H
    return points


# ---- Load pose v1.2 models ----

def load_pose_v1_2():
    """Load detector (YOLO) + SimCC pose model."""
    if not DETECTOR_PATH.exists():
        raise FileNotFoundError(f"Detector not found: {DETECTOR_PATH}")
    if not POSE_PATH.exists():
        raise FileNotFoundError(f"SimCC checkpoint not found: {POSE_PATH}")

    detector = YOLO(str(DETECTOR_PATH))
    golfer_class = 0  # v1.2 detector has single class 'golfer'

    ckpt = torch.load(POSE_PATH, map_location='cpu', weights_only=True)
    pose_model = SimCCPose20().to(DEVICE)
    pose_model.load_state_dict(ckpt['model_state_dict'], strict=True)
    pose_model.eval()

    # Warmup
    dummy = torch.zeros(1, 3, SIMCC_INPUT_H, SIMCC_INPUT_W, device=DEVICE)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        pose_model(dummy)
    torch.cuda.synchronize()

    print(f"Loaded detector: {DETECTOR_PATH}")
    print(f"Loaded SimCC: {POSE_PATH} (epoch {ckpt.get('epoch', '?')})")
    return detector, pose_model, golfer_class


# ---- Tracking pipeline ----

def run_pose_tracking(video_path, detector, pose_model, golfer_class, max_seconds=None):
    """Run YOLO + ByteTrack + SimCC on a video. Returns observations dict."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    track_stride = min(n_frames, max(1, int(np.ceil(fps / TRACK_TARGET_FPS))))
    max_source_frame = n_frames - 1
    if max_seconds is not None:
        max_source_frame = min(max_source_frame, max(0, int(np.floor(max_seconds * fps)) - 1))

    # ByteTrack config (temp file)
    tracker_yaml = Path('/content/pose_v1_2_bytetrack.yaml')
    tracker_yaml.write_text(
        f'tracker_type: bytetrack\n'
        f'track_high_thresh: {POSE_CONF}\n'
        f'track_low_thresh: {TRACK_LOW_THRESH}\n'
        f'new_track_thresh: {POSE_CONF}\n'
        f'track_buffer: {max(1, round(TRACK_BUFFER_SECONDS * TRACK_TARGET_FPS))}\n'
        f'match_thresh: {TRACK_MATCH_THRESH}\n'
        f'fuse_score: true\n',
        encoding='utf-8',
    )

    frame_indices, track_ids_list = [], []
    detection_confidence, boxes_xyxy, keypoints_list = [], [], []
    pending_crops, pending_metadata = [], []

    def flush_pose_batch():
        if not pending_crops:
            return
        batch = torch.from_numpy(np.stack(pending_crops)).to(DEVICE)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            x_logits, y_logits = pose_model(batch)
            pose_xy, pose_scores = decode_simcc(x_logits, y_logits)
        pose_xy = pose_xy.float().cpu().numpy()
        pose_scores = pose_scores.float().cpu().numpy()
        for xy, sc, meta in zip(pose_xy, pose_scores, pending_metadata):
            src_frame, tid, det_conf, det_box, crop_box = meta
            img_xy = pose_to_image(xy, crop_box)
            kp = np.concatenate([img_xy, np.clip(sc, 0.0, 1.0)[:, None]], axis=1).astype(np.float32)
            frame_indices.append(src_frame)
            track_ids_list.append(tid)
            detection_confidence.append(det_conf)
            boxes_xyxy.append(det_box)
            keypoints_list.append(kp)
        pending_crops.clear()
        pending_metadata.clear()

    results = detector.track(
        source=str(video_path), stream=True, tracker=str(tracker_yaml),
        conf=TRACK_LOW_THRESH, imgsz=POSE_IMGSZ, classes=[golfer_class],
        device=0, vid_stride=track_stride, verbose=False,
    )

    processed = 0
    for pi, result in enumerate(results):
        src_frame = min((pi + 1) * track_stride - 1, n_frames - 1)
        if src_frame > max_source_frame:
            break
        processed += 1
        if result.boxes is None or len(result.boxes) == 0 or result.boxes.id is None:
            continue
        conf = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
        cls_ids = result.boxes.cls.detach().cpu().numpy().astype(np.int32)
        ids = result.boxes.id.detach().cpu().numpy().astype(np.int32)
        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        valid = np.where((cls_ids == golfer_class) & (conf >= POSE_CONF))[0]
        if len(valid) == 0:
            continue
        best = valid[np.argmax(conf[valid])]
        det_box = boxes[best].copy()
        crop_box = expand_pose_box(det_box)
        rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)
        pending_crops.append(make_pose_crop(rgb, crop_box))
        pending_metadata.append((src_frame, int(ids[best]), float(conf[best]), det_box, crop_box))
        if len(pending_crops) >= SIMCC_BATCH:
            flush_pose_batch()
    flush_pose_batch()
    torch.cuda.synchronize()

    if tracker_yaml.exists():
        tracker_yaml.unlink()

    return {
        'fps': np.float32(fps), 'n_frames': np.int32(n_frames),
        'source_width': np.int32(width), 'source_height': np.int32(height),
        'tracking_fps': np.float32(fps / track_stride), 'track_stride': np.int32(track_stride),
        'processed_frames': np.int32(processed),
        'frame_indices': np.asarray(frame_indices, dtype=np.int32),
        'track_ids': np.asarray(track_ids_list, dtype=np.int32),
        'detection_confidence': np.asarray(detection_confidence, dtype=np.float32),
        'boxes_xyxy': np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4),
        'keypoints': np.asarray(keypoints_list, dtype=np.float32).reshape(-1, NUM_KEYPOINTS, 3),
    }


# ---- Tracklet stitching ----

def build_tracks_from_observations(data):
    """Stitch tracklets and return list of track dicts."""
    if len(data['frame_indices']) == 0:
        return []

    fps = float(data['fps'])
    track_stride = int(data['track_stride'])
    tracking_fps = float(data['tracking_fps'])
    max_gap_obs = max(1, int(round(STITCH_MAX_GAP_SEC * tracking_fps)))

    # Group by track_id
    unique_ids = np.unique(data['track_ids'])
    raw_specs = []
    for tid in unique_ids:
        idx = np.where(data['track_ids'] == tid)[0]
        raw_specs.append({
            'track_id': int(tid), 'indices': idx,
            'first_frame': int(data['frame_indices'][idx].min()),
            'last_frame': int(data['frame_indices'][idx].max()),
        })

    # Stitch candidates
    candidates = []
    for a in raw_specs:
        for b in raw_specs:
            delta = b['first_frame'] - a['last_frame']
            gap_obs = int(round(delta / track_stride)) - 1
            if gap_obs < 0 or gap_obs > max_gap_obs:
                continue
            ai = a['indices'][np.argmax(data['frame_indices'][a['indices']])]
            bi = b['indices'][np.argmin(data['frame_indices'][b['indices']])]
            abox = data['boxes_xyxy'][ai]; bbox = data['boxes_xyxy'][bi]
            # IoU
            ix1, iy1 = max(abox[0], bbox[0]), max(abox[1], bbox[1])
            ix2, iy2 = min(abox[2], bbox[2]), min(abox[3], bbox[3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            area_a = max(0, abox[2]-abox[0]) * max(0, abox[3]-abox[1])
            area_b = max(0, bbox[2]-bbox[0]) * max(0, bbox[3]-bbox[1])
            iou = inter / max(area_a + area_b - inter, 1e-9)
            # Center jump
            ac = np.array([(abox[0]+abox[2])/2, (abox[1]+abox[3])/2])
            bc = np.array([(bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2])
            diag = np.linalg.norm([abox[2]-abox[0], abox[3]-abox[1]])
            cj = float(np.linalg.norm(bc - ac) / max(diag, 1e-9))
            # Keypoint jump
            abody = data['keypoints'][ai, :BODY_KEYPOINTS]
            bbody = data['keypoints'][bi, :BODY_KEYPOINTS]
            vis = (abody[:, 2] >= KEYPOINT_CONF) & (bbody[:, 2] >= KEYPOINT_CONF)
            kj = float(np.linalg.norm(bbody[vis, :2] - abody[vis, :2], axis=1).mean() / max(diag, 1e-9)) if vis.any() else None
            ok = iou >= STITCH_MIN_IOU or cj <= STITCH_MAX_CENTER_JUMP
            if ok and kj is not None and kj <= STITCH_MAX_KEYPOINT_JUMP:
                candidates.append({'from': a['track_id'], 'to': b['track_id'], 'gap': gap_obs, 'iou': iou, 'cj': cj, 'kj': kj})

    candidates.sort(key=lambda c: (c['gap'], -c['iou'], c['kj']))
    incoming, outgoing, links = set(), {}, {}
    for c in candidates:
        if c['from'] in outgoing or c['to'] in incoming:
            continue
        outgoing[c['from']] = c['to']; incoming.add(c['to'])
        links[(c['from'], c['to'])] = c

    by_id = {s['track_id']: s for s in raw_specs}
    stitched = []
    for root in [tid for tid in by_id if tid not in incoming]:
        chain = [root]
        while chain[-1] in outgoing:
            chain.append(outgoing[chain[-1]])
        indices = np.concatenate([by_id[tid]['indices'] for tid in chain])
        indices = indices[np.argsort(data['frame_indices'][indices])]
        stitched.append({
            'track_id': chain[0], 'track_ids': tuple(chain),
            'indices': indices,
            'first_frame': int(data['frame_indices'][indices].min()),
            'last_frame': int(data['frame_indices'][indices].max()),
        })

    # Build final tracks
    tracks = []
    for spec in stitched:
        indices = spec['indices']
        frames = data['frame_indices'][indices].astype(np.int32)
        start_sec = spec['first_frame'] / fps
        end_sec = min(data['n_frames'] / fps, (spec['last_frame'] + track_stride) / fps)
        if end_sec - start_sec < MIN_TRACK_DURATION:
            continue
        tracks.append({
            'frame_indices': frames,
            'timestamps': frames.astype(np.float32) / fps,
            'keypoints': data['keypoints'][indices].astype(np.float32),
            'boxes_xyxy': data['boxes_xyxy'][indices].astype(np.float32),
            'detection_confidence': data['detection_confidence'][indices].astype(np.float32),
            'track_id': np.int32(spec['track_id']),
            'source_fps': np.float32(fps),
            'tracking_fps': np.float32(data['tracking_fps']),
            'track_stride': np.int32(track_stride),
            'source_width': np.int32(data['source_width']),
            'source_height': np.int32(data['source_height']),
        })
    tracks.sort(key=lambda t: (t['frame_indices'][0], t['frame_indices'][-1]))
    return tracks
