# ===== Paths =====
DATASET_ROOT = Path("/content/drive/MyDrive/golf_action_clf")

# 1. Thu muc chua Video
TRAIN_VIDEO_DIR = DATASET_ROOT / "train" / "liv_1_segment"     # Giai LIV
VAL_VIDEO_DIR   = DATASET_ROOT / "train" / "us_1_segment"      # Giai US
TEST_VIDEO_DIR  = DATASET_ROOT / "test"                        # Test

# 2. File Metadata (CSV)
METADATA_CSV      = DATASET_ROOT / "metadata" / "train_ds.csv"
TEST_METADATA_CSV = DATASET_ROOT / "metadata" / "test_ds.csv"

# 3. Pose v1.2 two-stage pipeline paths
DETECTOR_PATH = DATASET_ROOT / "pose_tune" / "artifact" / "train_v1_2" / "yolo26n_pose_v1" / "weights" / "best.pt"
POSE_PATH     = DATASET_ROOT / "pose_tune" / "artifact" / "train_v1_2" / "simcc20" / "best.pt"

# 4. Artifacts
ARTIFACT_DIR = DATASET_ROOT / "swing_putt_clf_v1_2"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTED_SEQUENCES_DIR = ARTIFACT_DIR / "extracted_sequences"
EXTRACTED_SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ===== Pose v1.2 Config =====
POSE_CONF = 0.20
POSE_IMGSZ = 1280
TRACK_TARGET_FPS = 10.0
TRACK_LOW_THRESH = 0.10
TRACK_MATCH_THRESH = 0.90
TRACK_BUFFER_SECONDS = 1.0
MIN_TRACK_DURATION = 0.80

SIMCC_INPUT_W = 288
SIMCC_INPUT_H = 384
SIMCC_SPLIT_RATIO = 2.0
SIMCC_X_BINS = int(SIMCC_INPUT_W * SIMCC_SPLIT_RATIO)
SIMCC_Y_BINS = int(SIMCC_INPUT_H * SIMCC_SPLIT_RATIO)
SIMCC_CROP_FACTOR = 1.25
SIMCC_BATCH = 32
SIMCC_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
SIMCC_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

STITCH_MAX_GAP_SEC = 0.10
STITCH_MIN_IOU = 0.50
STITCH_MAX_CENTER_JUMP = 0.05
STITCH_MAX_KEYPOINT_JUMP = 0.10
KEYPOINT_CONF = 0.10

# ===== Extraction Config =====
EXTRACT_FPS = 20
PRE_CONTEXT = 0.5
POST_CONTEXT = 0.5

# ===== Preprocessing Config =====
FIXED_LENGTH = 64
NUM_KEYPOINTS = 20         # 17 COCO + 3 custom (club_head, club_tail, ball)
NUM_CHANNELS = 3
BODY_KEYPOINTS = 17

# ===== Training Config =====
BATCH_SIZE = 32
NUM_EPOCHS = 150
EARLY_STOP_PATIENCE = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 10

# ===== ST-GCN Config =====
STGCN_LAYERS = [(3, 64), (64, 128), (128, 256), (256, 512)]
STGCN_TEMPORAL_KERNEL = 9
STGCN_DROPOUT = 0.3

# ===== LSTM Config =====
LSTM_HIDDEN = 256
LSTM_LAYERS = 2
LSTM_ATTN_HEADS = 4
LSTM_DROPOUT = 0.3

# ===== Keypoint Indices (20 KP) =====
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
CLUB_HEAD, CLUB_TAIL, BALL = 17, 18, 19

CLASS_NAMES = ["swing", "putt"]
NUM_CLASSES = len(CLASS_NAMES)

print(f"Classes: {CLASS_NAMES}")
print(f"Artifact dir: {ARTIFACT_DIR}")
print(f"Checkpoint dir: {CHECKPOINT_DIR}")
print(f"Extracted sequences dir: {EXTRACTED_SEQUENCES_DIR}")
print(f"Pose v1.2: detector + SimCC20")
