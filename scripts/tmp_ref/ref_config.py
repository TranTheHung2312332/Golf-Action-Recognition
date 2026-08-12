# ===== Paths =====
DATASET_ROOT = Path("/content/drive/MyDrive/golf_action_clf")

# 1. Thư mục chứa Video
TRAIN_VIDEO_DIR = DATASET_ROOT / "train" / "liv_1_segment"     # Giải LIV
VAL_VIDEO_DIR   = DATASET_ROOT / "train" / "us_1_segment"      # Giải US
TEST_VIDEO_DIR  = DATASET_ROOT / "test"                        # Thư mục Test (hãy sửa nếu bạn đặt tên khác)

# 2. File Metadata (CSV)
METADATA_CSV = DATASET_ROOT / "metadata" / "train_ds.csv"
TEST_METADATA_CSV  = DATASET_ROOT / "metadata" / "test_ds.csv"

POSE_MODEL_PATH = DATASET_ROOT / "pose_tune" / "artifact" / "train_v3" / "yolo26n_pose_v3" / "weights" / "best.pt"

# 3. Artifacts
ARTIFACT_DIR = DATASET_ROOT / "swing_putt_clf"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTED_SEQUENCES_DIR = ARTIFACT_DIR / "extracted_sequences_2"
EXTRACTED_SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints_2"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ===== YOLO Pose Config =====
POSE_MODEL_NAME = "yolo26n-pose.pt"  # fallback if fine-tuned not found
POSE_CONF = 0.25
POSE_IMGSZ = 960

# ===== Extraction Config =====
EXTRACT_FPS = 20           # FPS for keypoint extraction
PRE_CONTEXT = 0.5          # seconds before start_time
POST_CONTEXT = 0.5         # seconds after end_time

# ===== Preprocessing Config =====
FIXED_LENGTH = 64          # target number of frames
NUM_KEYPOINTS = 17         # 17 COCO keypoints (v3 chỉ dùng COCO, không có custom KP)
NUM_CHANNELS = 3           # x, y, confidence

# ===== Training Config =====
BATCH_SIZE = 32
NUM_EPOCHS = 150
EARLY_STOP_PATIENCE = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 10

# ===== ST-GCN Config =====
STGCN_LAYERS = [(3, 64), (64, 128), (128, 256), (256, 512)]  # (in_ch, out_ch) — 4 blocks
STGCN_TEMPORAL_KERNEL = 9
STGCN_DROPOUT = 0.3

# ===== LSTM Config =====
LSTM_HIDDEN = 256
LSTM_LAYERS = 2
LSTM_ATTN_HEADS = 4
LSTM_DROPOUT = 0.3

# ===== COCO + Custom Keypoint Indices =====
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
# V3 chỉ dùng 17 COCO keypoints (không có custom KP cho gậy/bóng)
# Giữ các tên biến cũ để tránh lỗi ở code tham chiếu
CLUB_HEAD, CLUB_TAIL, BALL = 17, 18, 19  # deprecated, không dùng với v3

BODY_KEYPOINTS = list(range(17))  # 0-16: COCO

CLASS_NAMES = ["swing", "putt"]
NUM_CLASSES = len(CLASS_NAMES)

print(f"Classes: {CLASS_NAMES}")
print(f"Artifact dir: {ARTIFACT_DIR}")
print(f"Checkpoint dir: {CHECKPOINT_DIR}")
print(f"Extracted sequences dir: {EXTRACTED_SEQUENCES_DIR}")
