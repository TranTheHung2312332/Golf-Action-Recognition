import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
from pathlib import Path

def debug_extraction_on_original_video(video_path, start_time, end_time, pose_model, num_frames_to_show=4):
    """
    Mô phỏng hàm extract_keypoint_sequence:
    Lấy frame gốc từ video, chạy YOLO, áp dụng tracking IoU để chọn đúng Golfer
    và vẽ kết quả (Bounding box + Keypoints) lên ảnh.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  -> Lỗi: Không thể mở video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Lấy lề thời gian giống y hệt pipeline[cite: 1]
    extract_start = max(0.0, start_time - PRE_CONTEXT)
    extract_end = end_time + POST_CONTEXT
    extract_step = max(1, int(round(fps / EXTRACT_FPS)))

    prev_box = None
    frame_idx = 0
    visualized_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = frame_idx / fps
        # Bỏ qua các frame nằm ngoài khoảng thời gian
        if t < extract_start:
            frame_idx += 1
            continue
        if t > extract_end:
            break

        if frame_idx % extract_step != 0:
            frame_idx += 1
            continue

        # 1. Chạy YOLO Pose[cite: 1]
        results = pose_model.predict(frame, imgsz=POSE_IMGSZ, conf=POSE_CONF, verbose=False)
        result = results[0]

        # 2. Logic tracking IoU để chọn đúng người[cite: 1]
        best_idx = -1
        boxes = None
        if result.boxes is not None and len(result.boxes) > 0 and result.keypoints is not None and result.keypoints.xy is not None:
            boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
            det_confs = result.boxes.conf.cpu().numpy().astype(np.float32)

            if len(boxes) == 1:
                best_idx = 0
            elif prev_box is not None:
                bx1, by1, bx2, by2 = prev_box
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

        # 3. Vẽ lên frame gốc
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)

                if i == best_idx:
                    # Người ĐƯỢC CHỌN (Golfer): Vẽ Box Đỏ, Keypoints Xanh lá
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (255, 0, 0), 4)
                    cv2.putText(frame_rgb, "TRACKED GOLFER", (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

                    kxy = result.keypoints.xy.cpu().numpy()[i]
                    kconf = result.keypoints.conf.cpu().numpy()[i]
                    for k, (x, y) in enumerate(kxy):
                        if kconf[k] > 0.1:  # Chỉ vẽ keypoints có độ tin cậy > 0.1[cite: 1]
                            cv2.circle(frame_rgb, (int(x), int(y)), 6, (0, 255, 0), -1)
                else:
                    # NGƯỜI BỊ LOẠI: Vẽ Box Xám mờ
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (150, 150, 150), 2)

        if best_idx != -1:
            prev_box = boxes[best_idx]

        visualized_frames.append(frame_rgb)
        frame_idx += 1

    cap.release()

    # 4. Hiển thị dàn trải các frame để kiểm tra
    if not visualized_frames:
        print("  -> Không tìm thấy frame nào hợp lệ trong khoảng thời gian này!")
        return

    indices = np.linspace(0, len(visualized_frames) - 1, min(num_frames_to_show, len(visualized_frames)), dtype=int)

    fig, axes = plt.subplots(1, len(indices), figsize=(6 * len(indices), 8))
    if len(indices) == 1: axes = [axes]

    for ax, idx in zip(axes, indices):
        ax.imshow(visualized_frames[idx])
        ax.set_title(f"Frame {idx}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# =========================================================
# Lấy ngẫu nhiên 5 video trong metadata CSV để kiểm tra
# =========================================================
print("Đang đọc metadata và lấy mẫu thử nghiệm...")
df_meta = pd.read_csv(METADATA_CSV)

# Làm sạch cột thời gian bằng Regex[cite: 1]
df_meta["begin"] = df_meta["begin"].astype(str).str.extract(r'([0-9]*\.?[0-9]+)')[0].astype(float)
df_meta["end"] = df_meta["end"].astype(str).str.extract(r'([0-9]*\.?[0-9]+)')[0].astype(float)

valid_rows = df_meta[df_meta["begin"].notna() & df_meta["end"].notna()].dropna(subset=['file'])

if not valid_rows.empty:
    num_samples = min(5, len(valid_rows))
    samples = valid_rows.sample(num_samples)

    for i, (index, sample) in enumerate(samples.iterrows()):
        # Xử lý tên file[cite: 1]
        file_name = str(sample["file"]).strip()
        if not file_name.endswith(".mp4"):
            try:
                file_name = f"chunk_{int(file_name):03d}.mp4"
            except ValueError:
                file_name = f"{file_name}.mp4"

        # Đường dẫn file
        vid_path = TRAIN_VIDEO_DIR / file_name

        print("-" * 60)
        print(f"[{i+1}/{num_samples}] Kiểm tra Video: {file_name} | Đoạn: {sample['begin']}s -> {sample['end']}s")

        if vid_path.exists():
            debug_extraction_on_original_video(
                video_path=vid_path,
                start_time=sample["begin"],
                end_time=sample["end"],
                pose_model=pose_model,
                num_frames_to_show=4
            )
        else:
            print(f"  -> Lỗi: Không tìm thấy file {vid_path}.")
else:
    print("Dữ liệu metadata trống hoặc không hợp lệ!")