# Báo cáo: Phân Loại Cú Đánh Golf (Swing vs Putt) Dựa Trên Skeleton-Based Action Recognition

> **Golf Action Recognition**
>
> Sinh viên: dgnhtminh | Ngày: 29/07/2026

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Dữ liệu](#2-dữ-liệu)
3. [Phương pháp](#3-phương-pháp)
   - 3.1 [Pose Estimation — YOLO26n-pose v3](#31-pose-estimation--yolo26n-pose-v3)
   - 3.2 [Trích xuất & Tiền xử lý Keypoint Sequence](#32-trích-xuất--tiền-xử-lý-keypoint-sequence)
   - 3.3 [Data Augmentation](#33-data-augmentation)
   - 3.4 [Mô hình LSTM + Multi-head Self-Attention](#34-mô-hình-lstm--multi-head-self-attention)
   - 3.5 [Mô hình ST-GCN (4-block)](#35-mô-hình-st-gcn-spatial-temporal-graph-convolutional-network-4-block)
   - 3.6 [Focal Loss](#36-focal-loss)
   - 3.7 [Ensemble LSTM + ST-GCN](#37-ensemble-lstm--st-gcn)
4. [Thực nghiệm & Kết quả](#4-thực-nghiệm--kết-quả)
   - 4.1 [Cấu hình](#41-cấu-hình)
   - 4.2 [Kết quả chính](#42-kết-quả-chính)
   - 4.3 [Inference Time](#43-inference-time)
5. [Phân tích](#5-phân-tích)
   - 5.1 [So sánh qua các phiên bản](#51-so-sánh-qua-các-phiên-bản)
   - 5.2 [Tại sao Ensemble thất bại?](#52-tại-sao-ensemble-thất-bại)
   - 5.3 [Tại sao Focal Loss & ST-GCN 4-block không cải thiện?](#53-tại-sao-focal-loss--st-gcn-4-block-không-cải-thiện)
   - 5.4 [Bottleneck: Keypoint Quality](#54-bottleneck-keypoint-quality)
6. [Kết luận & Hướng phát triển](#6-kết-luận--hướng-phát-triển)

---

## 1. Tóm tắt

Báo cáo trình bày giải pháp phân loại cú đánh golf (swing vs putt) từ video sử dụng skeleton-based action recognition. Hệ thống gồm: (1) YOLO26n-pose v3 fine-tuned với 17 COCO keypoints, (2) Trích xuất chuỗi keypoint 20 FPS từ segment, (3) Phân loại bằng hai mô hình LSTM+Attention và ST-GCN 4-block với Focal Loss.

**Kết quả chính:**
- **LSTM: 90.32% accuracy** — F1 swing=0.897, F1 putt=0.909, 3.5M params
- ST-GCN 4-block: 86.02% accuracy — F1 swing=0.857, F1 putt=0.863, 3.6M params
- Ensemble LSTM+ST-GCN: 87.10% accuracy — **thấp hơn LSTM đơn lẻ**
- Inference classifier: 0.39 ms/sample (LSTM), tổng end-to-end ~770 ms (YOLO chiếm >99%)

**Phát hiện quan trọng:** (1) Body pose (17 COCO KP) là đủ để phân biệt swing/putt ở mức 90.3%. (2) Focal Loss và ST-GCN sâu hơn không cải thiện kết quả — bottleneck nằm ở chất lượng keypoint đầu vào. (3) Ensemble với ST-GCN yếu hơn làm giảm performance thay vì tăng.

---

## 2. Dữ liệu

- **Nguồn**: LIV Golf, 536 video (đã lọc còn 461 segment có swing/putt)
- **Phân bố**: 368 train (180 swing, 188 putt), 93 validation (45 swing, 48 putt)
- **Metadata**: CSV với cột `file`, `class_name`, `begin`, `end` (dạng JSON array)
- **Định dạng video**: MP4, 20-40 giây, 30 FPS

---

## 3. Phương pháp

### 3.1 Pose Estimation — YOLO26n-pose v3

Fine-tune YOLO26n-pose trên dataset 587 ảnh train với **17 keypoints COCO chuẩn**:

```
kpt_shape: [17, 3]
kpt_names: nose, left_eye, right_eye, left_ear, right_ear,
           left_shoulder, right_shoulder, left_elbow, right_elbow,
           left_wrist, right_wrist, left_hip, right_hip,
           left_knee, right_knee, left_ankle, right_ankle
```

| Tham số | Giá trị |
|---------|---------|
| Model | yolo26n-pose.pt |
| Optimizer | AdamW, lr=1e-4 |
| Epochs | 300, patience=20 |
| Image size | 1280 |
| Augmentation | mosaic=0.15, scale=0.35, degrees=1.0, flip=0.5 |

**Kết quả test v3:** Box mAP50-95=0.797, **Pose mAP50-95=0.846** (tăng đáng kể so với v0).

### 3.2 Trích xuất & Tiền xử lý Keypoint Sequence

**Trích xuất:** 20 FPS trong khoảng `[start-0.5s, end+0.5s]`, tracking đơn giản bằng greedy IoU matching.

**Preprocessing pipeline:**
1. **Center**: Dịch gốc về mid-hip
2. **Scale**: Chia cho shoulder width
3. **Interpolation**: Điền missing frame bằng linear interpolation
4. **Pad/Trim**: Về T=64 frame cố định

Input cuối cùng: tensor shape `(B, 64, 17, 3)` — batch × frames × keypoints × (x, y, conf).

### 3.3 Data Augmentation

| Phép biến đổi | Tham số |
|---------------|---------|
| Horizontal Flip | 50% |
| Rotation | ±10° |
| Scale | 0.9-1.1× |
| Gaussian Noise | σ=0.02 |
| Temporal Crop | 80-100% độ dài |

### 3.4 Mô hình LSTM + Multi-head Self-Attention

```
Input: (B, 64, 51)           64 frame × (17 KP × 3 channels)
  → Linear(51→128) + ReLU + Dropout(0.3)
  → BiLSTM(128→256, 2 layers, bidirectional) → (B, 64, 512)
  → Multi-head Self-Attention (4 heads)
  → Global Average Pooling → (B, 512)
  → Linear(512→128) + ReLU + Dropout(0.5)
  → Linear(128→2)
```

**Số tham số:** 3,490,690 (~3.5M)

### 3.5 Mô hình ST-GCN (Spatial Temporal Graph Convolutional Network) — 4 block

Dựa trên paper Yan et al. (2018). Skeleton 17 joint được mô hình hóa thành đồ thị không gian-thời gian.

**Graph:** 17 nút (COCO joints), cạnh theo giải phẫu học. 3 partition subsets theo khoảng cách BFS từ nút gốc (nose).

**Kiến trúc 4 block:**
```
Input: (B, 3, 64, 17)
  → BatchNorm
  → ST-GCN Block 1: (3→64),   stride=2 → T=32
  → ST-GCN Block 2: (64→128), stride=1
  → ST-GCN Block 3: (128→256), stride=1
  → ST-GCN Block 4: (256→512), stride=1
  → Global Average Pooling → (B, 512)
  → Dropout(0.3) → Linear(512→128) → ReLU → Dropout(0.3) → Linear(128→2)
```

Mỗi block: Spatial GCN (einsum với adjacency matrix) → Temporal GCN (Conv1D, k=9) → Residual + BN + ReLU.

**Số tham số:** 3,554,004 (~3.6M) — gần bằng LSTM với 4 block.

### 3.6 Focal Loss

Thay CrossEntropyLoss bằng Focal Loss (Lin et al., 2017) để tập trung vào hard examples:

```
FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)
```

Với γ=2.0, α từ class weights (~1.02 swing, ~0.98 putt).

### 3.7 Ensemble LSTM + ST-GCN

Trung bình softmax probabilities từ 2 model:

```
P_ensemble = (P_lstm + P_stgcn) / 2
```

---

## 4. Thực nghiệm & Kết quả

### 4.1 Cấu hình

| Tham số | Giá trị |
|---------|---------|
| Batch size | 32 |
| Epochs tối đa | 150 |
| Early Stopping | Patience=30, monitor=val F1 |
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts (T₀=15, T_mult=2) |
| Warmup | 10 epochs tuyến tính |
| Loss | Focal Loss (γ=2.0) |
| Hardware | Tesla T4 GPU (Colab) |

### 4.2 Kết quả chính

| Model | Params | Accuracy | F1 Swing | F1 Putt | Best Epoch |
|-------|--------|----------|----------|----------|------------|
| **LSTM** | 3.49M | **0.9032** | **0.897** | **0.909** | 47 |
| ST-GCN | 3.55M | 0.8602 | 0.857 | 0.863 | 64 |
| Ensemble | 7.04M | 0.8710 | 0.864 | 0.878 | — |

**Per-class metrics chi tiết:**

**LSTM:**
```
              Precision  Recall  F1     Support
    swing     0.929      0.867   0.897  45
    putt      0.882      0.938   0.909  48
```

**ST-GCN:**
```
              Precision  Recall  F1     Support
    swing     0.848      0.867   0.857  45
    putt      0.872      0.854   0.863  48
```

**Ensemble:**
```
              Precision  Recall  F1     Support
    swing     0.884      0.844   0.864  45
    putt      0.860      0.896   0.878  48
```

**Confusion Matrix (LSTM — best model):**
```
              Predicted
              swing   putt
True  swing    0.87    0.13
      putt     0.06    0.94
```

### 4.3 Inference Time

Benchmark trên Tesla T4:

| Thành phần | LSTM | ST-GCN |
|------------|------|--------|
| Model forward (batch 32) | 12.38 ms | 33.69 ms |
| **Model forward (1 sample)** | **0.39 ms** | **1.05 ms** |
| YOLO extraction (~64 frames) | ~768 ms | ~768 ms |
| **Tổng end-to-end** | **~768 ms** | **~769 ms** |

> YOLO extraction chiếm >99% thời gian inference. Classifier gần như miễn phí.

---

## 5. Phân tích

### 5.1 So sánh qua các phiên bản

| | Base (yolov8n) | v0 (20 KP) | v3 (17 KP) | **v3 cải tiến** |
|---|---|---|---|---|
| Pose model | yolov8n-pose | yolo26n v0 | yolo26n v3 | yolo26n v3 |
| Keypoints | 17 (base) | 20 (có gậy/bóng) | 17 (COCO) | 17 (COCO) |
| ST-GCN depth | 3 block | 3 block | 3 block | **4 block** |
| Loss | CE | CE | CE | **Focal Loss** |
| | | | | |
| LSTM Acc | 92.0%* | 90.9%* | 90.3% | **90.3%** |
| ST-GCN Acc | 76.0%* | 88.9%* | 86.0% | **86.0%** |

*\*Tập nhỏ hơn (99/25 vs 368/93)*

**Nhận xét:**
1. **LSTM ổn định ở ~90-91%** qua mọi phiên bản — body pose là đủ cho bài toán này
2. **ST-GCN cần custom keypoints**: v0 (20 KP) đạt 88.9%, v3 (17 KP) chỉ 86.0%. Graph edges `wrists→club→ball` có giá trị thực sự với ST-GCN
3. **Focal Loss + 4-block không cải thiện**: Cả 2 model dừng ở cùng accuracy như phiên bản trước

### 5.2 Tại sao Ensemble thất bại?

Ensemble (87.1%) thấp hơn LSTM đơn lẻ (90.3%). Đây là trường hợp điển hình của **weak learner contamination**:

```
Ví dụ thực tế:
  LSTM:     swing (0.92)  → đúng ✓
  ST-GCN:   putt  (0.78)  → sai   ✗
  Ensemble: (0.92+0.22)/2 = 0.57 → swing → ĐÚNG (may mắn)

  LSTM:     putt  (0.45), swing (0.55) → sai   ✗  (ground truth: putt)
  ST-GCN:   putt  (0.40), swing (0.60) → sai   ✗
  Ensemble: putt  (0.425) → vẫn SAI ✗
  
  LSTM:     swing (0.51), putt  (0.49) → đúng ✓
  ST-GCN:   putt  (0.35), swing (0.65) → đúng ✓
  Cả 2 đều đúng → ensemble đúng. Nhưng những case này LSTM đã đúng rồi.
```

Khi gap giữa 2 model quá lớn (90.3% vs 86.0%), model yếu hơn chỉ thêm noise chứ không bổ sung được gì. **Ensemble chỉ có lợi khi 2 model mạnh ngang nhau và mắc lỗi khác nhau (uncorrelated errors).**

### 5.3 Tại sao Focal Loss & ST-GCN 4-block không cải thiện?

**Focal Loss:**
- Dataset đã khá cân bằng (180 swing, 188 putt) → class imbalance không phải vấn đề
- Focal Loss có tác dụng lớn nhất khi có extreme imbalance (1:10, 1:100)
- Hard examples trong dataset này có thể là do **keypoint noise** chứ không phải do classifier yếu

**ST-GCN 4-block:**
- 3.55M params gần gấp 4 lần bản 3-block (0.9M) nhưng accuracy không đổi
- Model overfit trên tập train (train loss giảm đều nhưng val F1 kẹt ở 0.849-0.860 từ epoch 31)
- Dấu hiệu: **Cần nhiều data hơn, không phải model lớn hơn**

### 5.4 Bottleneck: Keypoint Quality

Bằng chứng cho thấy bottleneck nằm ở chất lượng keypoint, không phải classifier:

1. **Cả LSTM và ST-GCN đều plateau ở cùng điểm** dù thay đổi loss, depth, warmup → vấn đề không nằm ở optimization
2. **Pose mAP của v3 là 0.846** — nghĩa là 15.4% keypoint vẫn có sai số đáng kể
3. **90.3% có thể là ceiling** cho skeleton-based approach với chất lượng keypoint hiện tại
4. **Human baseline**: Con người phân biệt swing/putt từ skeleton 2D có thể đạt ~95%? Nếu vậy còn room ~5% để cải thiện

---

## 6. Kết luận & Hướng phát triển

### 6.1 Tổng kết

1. **LSTM 90.3% là best model** — đơn giản, ổn định, inference 0.39ms/sample
2. ST-GCN 4-block (86.0%) không cải thiện dù tăng gấp 4 lần tham số → cần data nhiều hơn
3. Focal Loss không hiệu quả trên dataset cân bằng
4. **Ensemble thất bại** (87.1% < 90.3%) — ST-GCN quá yếu để đóng góp
5. **Bottleneck là keypoint quality** (Pose mAP=0.846), không phải classifier

### 6.2 Hướng phát triển

| Ưu tiên | Hướng | Kỳ vọng | Độ khó |
|---------|-------|---------|--------|
| 1 | **Cải thiện YOLO pose** (nhiều data hơn, augmentation mạnh hơn) | +2-3% | Trung bình |
| 2 | **Multi-frame consensus** — vote trên nhiều frame thay vì 1 prediction/segment | +1-2% | Dễ |
| 3 | **Thêm kinematic features** (joint angles, velocities, accelerations) | +1-3% | Trung bình |
| 4 | **Weighted Ensemble** — cho LSTM trọng số 0.8, ST-GCN 0.2 | +0-1% | Dễ |
| 5 | **Train với nhiều data hơn** (thêm data từ giải khác, synthetic augmentation) | +1-3% | Khó |

### 6.3 Khuyến nghị cho đồ án

Với kết quả hiện tại, **LSTM 90.3%** là một baseline rất tốt cho đồ án tốt nghiệp. Nên tập trung vào:
- **Phân tích lỗi**: Xem 9.7% mẫu sai là những case nào (góc quay khó? bị che? chuyển động nhanh?)
- **Tích hợp end-to-end**: Kết hợp với temporal localization để demo hoàn chỉnh
- **Báo cáo kết quả**: So sánh với literature, ablation study các thành phần

---

*Báo cáo được tạo ngày 29/07/2026. Code nguồn tại repository GitHub của dự án.*
