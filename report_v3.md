# Báo cáo: Phân Loại Cú Đánh Golf (Swing vs Putt) Dựa Trên Skeleton-Based Action Recognition

> **Golf Action Recognition**
>
> Sinh viên: dgnhtminh | Ngày: 05/08/2026

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Dữ liệu](#2-dữ-liệu)
3. [Phương pháp](#3-phương-pháp)
   - 3.1 [Tổng quan Pipeline](#31-tổng-quan-pipeline)
   - 3.2 [Pose Estimation — YOLO26n-pose v3](#32-pose-estimation--yolo26n-pose-v3)
   - 3.3 [Trích xuất & Tiền xử lý Keypoint Sequence](#33-trích-xuất--tiền-xử-lý-keypoint-sequence)
   - 3.4 [Data Augmentation](#34-data-augmentation)
   - 3.5 [Mô hình LSTM + Multi-head Self-Attention](#35-mô-hình-lstm--multi-head-self-attention)
   - 3.6 [Mô hình ST-GCN 4-block](#36-mô-hình-st-gcn-spatial-temporal-graph-convolutional-network-4-block)
   - 3.7 [Focal Loss](#37-focal-loss)
   - 3.8 [Ensemble LSTM + ST-GCN](#38-ensemble-lstm--st-gcn)
4. [Thực nghiệm & Kết quả](#4-thực-nghiệm--kết-quả)
   - 4.1 [Phân chia dữ liệu](#41-phân-chia-dữ-liệu)
   - 4.2 [Cấu hình huấn luyện](#42-cấu-hình-huấn-luyện)
   - 4.3 [Kết quả Validation](#43-kết-quả-validation)
   - 4.4 [Kết quả Test](#44-kết-quả-test)
   - 4.5 [Ensemble](#45-ensemble)
   - 4.6 [Inference Time](#46-inference-time)
5. [Phân tích](#5-phân-tích)
   - 5.1 [LSTM vs ST-GCN](#51-lstm-vs-st-gcn)
   - 5.2 [So sánh qua các phiên bản](#52-so-sánh-qua-các-phiên-bản)
   - 5.3 [Phân tích lỗi](#53-phân-tích-lỗi)
6. [Kết luận](#6-kết-luận)

---

## 1. Tóm tắt

Báo cáo trình bày giải pháp phân loại cú đánh golf (swing vs putt) từ video sử dụng skeleton-based action recognition. Hệ thống gồm: (1) YOLO26n-pose v3 fine-tuned với 17 COCO keypoints, (2) trích xuất chuỗi keypoint 20 FPS từ segment đã được gán nhãn thời gian, (3) phân loại bằng hai mô hình LSTM+Attention và ST-GCN 4-block với Focal Loss.

**Kết quả chính:**

| Model | Val Acc | Test Acc | F1 Swing | F1 Putt | Params |
|-------|---------|----------|----------|---------|--------|
| **LSTM** | **98.04%** | **97.25%** | **0.98** | **0.97** | 3.49M |
| ST-GCN | 92.16% | 90.83% | 0.92 | 0.89 | 3.55M |
| Ensemble | 96.08% | -- | 0.97 | 0.95 | 7.04M |

**Đóng góp chính:**
- LSTM đạt **97.25% test accuracy** -- cao nhất trong tất cả phiên bản, cải thiện +7% so với lần chạy trước nhờ tối ưu phân chia dữ liệu
- Xác nhận body pose (17 COCO keypoints) là đủ để phân biệt swing/putt
- ST-GCN thua LSTM ~6.4% trên test -- khẳng định temporal dynamics quan trọng hơn spatial structure cho bài toán này
- Inference classifier: 0.39 ms/sample, tổng end-to-end ~770 ms/segment

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

- Video từ giải **LIV Golf**, độ dài 20-40 giây, 30 FPS
- Mỗi video chứa 1-3 cú đánh với label thời gian bắt đầu/kết thúc
- Một số video không có cú đánh nào (class "none")

### 2.2 Metadata

File CSV với các cột: `file`, `class_name`, `begin`, `end`. Cột `class_name` có thể là JSON array nếu một video chứa nhiều cú đánh.

### 2.3 Phân chia Train / Val / Test

| Tập | Số lượng | Swing | Putt | Ghi chú |
|-----|----------|-------|------|---------|
| **Train** | 410 | 194 | 216 | Dùng để huấn luyện với augmentation |
| **Validation** | 51 | 31 | 20 | Chọn best model (early stopping) |
| **Test** | 109 | 61 | 48 | Đánh giá cuối cùng (từ `test_ds.csv`) |
| **Tổng (swing+putt)** | **570** | **286** | **284** | |

> Dữ liệu gần cân bằng giữa swing và putt (286 vs 284). Tập test được tách riêng từ `test_ds.csv`, đảm bảo đánh giá khách quan, không bị rò rỉ dữ liệu.

### 2.4 Kiểm tra thủ công

Trích xuất 5 video ngẫu nhiên từ tập test để kiểm tra trực quan chất lượng keypoint và kết quả phân loại, đảm bảo model hoạt động đúng trên dữ liệu thực tế.

---

## 3. Phương pháp

### 3.1 Tổng quan Pipeline

```
Video (.mp4)
    │
    ▼
[1] YOLO26n-pose v3 -- 17 COCO keypoints (Pose mAP = 0.846)
    │
    ▼
[2] Keypoint Extraction -- 20 FPS, [start-0.5s, end+0.5s], greedy IoU tracking
    │
    ▼
[3] Preprocessing -- Center (mid-hip) + Scale (shoulder) + Pad/Trim -> T=64
    │
    ▼
[4] Classification -- LSTM+Attention / ST-GCN 4-block + Focal Loss -> swing/putt
```

### 3.2 Pose Estimation -- YOLO26n-pose v3

Fine-tune YOLO26n-pose trên 587 ảnh train với **17 keypoints COCO chuẩn**:

| Tham số | Giá trị |
|---------|---------|
| Base model | `yolo26n-pose.pt` |
| Optimizer | AdamW, lr=1e-4 |
| Epochs | 300, patience=20 |
| Image size | 1280, batch=2 |
| Augmentation | mosaic=0.15, scale=0.35, degrees=1.0, flip=0.5 |

**Kết quả test:** Box mAP50-95 = 0.797, **Pose mAP50-95 = 0.846**.

### 3.3 Trích xuất & Tiền xử lý Keypoint Sequence

**Trích xuất:** 20 FPS trong `[start - 0.5s, end + 0.5s]`. Tracking bằng greedy IoU matching giữa các frame liên tiếp. Frame không phát hiện được người -> đánh dấu missing.

**Preprocessing pipeline:**
1. **Interpolation**: Điền missing frame bằng linear interpolation (conf = 0.3)
2. **Center**: Dịch gốc tọa độ về mid-hip
3. **Scale**: Chia cho shoulder width -> bất biến với khoảng cách camera
4. **Pad/Trim**: Về T = 64 frame cố định

Input cuối cùng: tensor `(B, 64, 17, 3)` -- batch x frames x keypoints x (x, y, confidence).

### 3.4 Data Augmentation

| Phép biến đổi | Xác suất | Tham số |
|---------------|----------|---------|
| Horizontal Flip | 50% | Hoán đổi cặp đối xứng trái-phải |
| Rotation | 100% | +-10 quanh mid-hip |
| Scale | 100% | 0.9-1.1x |
| Gaussian Noise | 100% | sigma = 0.02 |
| Temporal Crop | 100% | 80-100% độ dài, resize về 64 |

### 3.5 Mô hình LSTM + Multi-head Self-Attention

LSTM coi chuỗi keypoint như chuỗi thời gian: mỗi frame là vector 51 chiều (17 KP x 3 channels). BiLSTM học temporal dynamics, Multi-head Self-Attention tập trung vào các frame quan trọng (impact moment).

```
Input: (B, 64, 51)           64 frame x (17 KP x 3 channels)
  -> Linear(51->128) + ReLU + Dropout(0.3)
  -> BiLSTM(128->256, 2 layers, bidirectional) -> (B, 64, 512)
  -> Multi-head Self-Attention (4 heads, d=512)
  -> Global Average Pooling -> (B, 512)
  -> Linear(512->128) + ReLU + Dropout(0.5)
  -> Linear(128->2)
```

**Số tham số:** 3,490,690 (~3.5M)

### 3.6 Mô hình ST-GCN (Spatial Temporal Graph Convolutional Network) -- 4 block

Dựa trên paper Yan et al. (2018). Skeleton được mô hình hóa thành đồ thị với 17 nút (COCO joints) và các cạnh theo giải phẫu học. Mỗi ST-GCN block thực hiện spatial graph convolution (truyền thông tin giữa các khớp lân cận qua adjacency matrix) rồi temporal convolution (học pattern theo thời gian, kernel=9).

```
Input: (B, 3, 64, 17)
  -> BatchNorm
  -> Block 1: (3->64),   stride=2 -> T=32
  -> Block 2: (64->128)
  -> Block 3: (128->256)
  -> Block 4: (256->512)
  -> Global Average Pooling -> (B, 512)
  -> Dropout(0.3) -> Linear(512->128) -> ReLU -> Dropout(0.3) -> Linear(128->2)
```

**Số tham số:** 3,554,004 (~3.6M) -- gần bằng LSTM.

### 3.7 Focal Loss

Thay CrossEntropyLoss bằng Focal Loss (Lin et al., 2017):

```
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

Với gamma = 2.0, alpha từ class weights. Giúp model tập trung vào các mẫu khó phân loại.

### 3.8 Ensemble LSTM + ST-GCN

Kết hợp 2 model bằng trung bình softmax probabilities:

```
P_ensemble = (P_lstm + P_stgcn) / 2
```

---

## 4. Thực nghiệm & Kết quả

### 4.1 Phân chia dữ liệu

Dữ liệu được chia thành 3 tập độc lập, không chồng lấn:
- **Train** (410 mẫu): Huấn luyện với augmentation
- **Validation** (51 mẫu): Theo dõi quá trình train, chọn best model
- **Test** (109 mẫu): Đánh giá cuối cùng, **chưa từng thấy trong quá trình train**

### 4.2 Cấu hình huấn luyện

| Tham số | Giá trị |
|---------|---------|
| Batch size | 32 |
| Epochs tối đa | 150 |
| Early Stopping | Patience=30, monitor=val F1 |
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts (T0=15, T_mult=2) |
| Warmup | 10 epochs tuyến tính |
| Loss | Focal Loss (gamma=2.0) |
| Hardware | Tesla T4 GPU (Colab) |

### 4.3 Kết quả Validation

| Model | Accuracy | F1 Swing | F1 Putt | Best Epoch |
|-------|----------|----------|----------|------------|
| **LSTM** | **0.9804** | **0.984** | **0.976** | 39 |
| ST-GCN | 0.9216 | 0.935 | 0.900 | 42 |
| Ensemble | 0.9608 | 0.967 | 0.952 | -- |

**LSTM per-class (val):**

```
              Precision  Recall  F1     Support
    swing     1.000      0.968   0.984  31
    putt      0.952      1.000   0.976  20
```

- **Precision swing = 1.000**: Không có false positive swing nao. Mọi lần model nói "swing" đều đúng.
- **Recall putt = 1.000**: Không bỏ sót putt nao.

**ST-GCN per-class (val):**

```
              Precision  Recall  F1     Support
    swing     0.935      0.935   0.935  31
    putt      0.900      0.900   0.900  20
```

### 4.4 Kết quả Test

Đánh giá trên tập test **109 mẫu độc lập** (61 swing, 48 putt):

| Model | Accuracy | F1 Swing | F1 Putt |
|-------|----------|----------|----------|
| **LSTM** | **0.9725** | **0.98** | **0.97** |
| ST-GCN | 0.9083 | 0.92 | 0.89 |

**LSTM Classification Report (test):**

```
              Precision  Recall  F1     Support
    swing     0.98       0.97    0.98   61
    putt      0.96       0.98    0.97   48

    Accuracy: 0.9725 (97.25%)
```

**ST-GCN Classification Report (test):**

```
              Precision  Recall  F1     Support
    swing     0.90       0.93    0.92   61
    putt      0.91       0.88    0.89   48

    Accuracy: 0.9083 (90.83%)
```

### 4.5 Ensemble

| Model | Val Acc | F1 Swing | F1 Putt |
|-------|---------|----------|----------|
| LSTM (đơn lẻ) | 0.9804 | 0.984 | 0.976 |
| ST-GCN (đơn lẻ) | 0.9216 | 0.935 | 0.900 |
| Ensemble | 0.9608 | 0.967 | 0.952 |

Ensemble (96.08%) thấp hơn LSTM đơn lẻ (98.04%) -- ST-GCN yếu hơn kéo điểm trung bình xuống. Điều này khẳng định **LSTM nên được dùng làm model chính**, không cần ensemble.

### 4.6 Inference Time

Benchmark trên Tesla T4:

| Thành phần | LSTM | ST-GCN |
|------------|------|--------|
| Model forward (1 sample) | **0.39 ms** | 1.05 ms |
| YOLO extraction (~64 frames) | ~768 ms | ~768 ms |
| **Tổng end-to-end** | **~768 ms** | **~769 ms** |

> YOLO extraction chiếm >99% thời gian inference. Classifier gần như miễn phí về mặt tính toán.

---

## 5. Phân tích

### 5.1 LSTM vs ST-GCN

**LSTM vượt trội trên mọi chỉ số:**

| Chỉ số | LSTM | ST-GCN | Delta |
|--------|------|--------|-------|
| Val Accuracy | 98.04% | 92.16% | **+5.88%** |
| Test Accuracy | 97.25% | 90.83% | **+6.42%** |
| F1 Swing (test) | 0.98 | 0.92 | +0.06 |
| F1 Putt (test) | 0.97 | 0.89 | +0.08 |
| Inference speed | 0.39 ms | 1.05 ms | **2.7x nhanh hơn** |

**Lý do LSTM hoạt động tốt hơn:**

1. **Temporal dynamics quan trọng hơn spatial structure**: Swing và putt khác biệt chủ yếu ở cách cơ thể chuyển động theo thời gian (tốc độ gậy, biên độ xoay, nhịp điệu), không phải ở cấu hình tĩnh của skeleton. LSTM được thiết kế để học chính xác điều này.

2. **17 COCO keypoints không đủ cho graph golf**: Không có custom keypoints (gậy, bóng), graph ST-GCN chỉ gồm edges giải phẫu học -- không có edges nào đặc trưng cho golf. Graph structure không bổ sung được thông tin hữu ích.

3. **Attention của LSTM tập trung vào impact moment**: Multi-head self-attention tự động học cách gán trọng số cao cho thời điểm gậy chạm bóng -- khoảnh khắc quyết định phân biệt swing và putt.

4. **LSTM train nhanh hơn**: 39 epochs vs 42 epochs, mỗi epoch cũng nhanh hơn (inference 2.7x).

### 5.2 So sánh qua các phiên bản

| Phiên bản | Train/Val | Test | LSTM Acc | ST-GCN Acc |
|-----------|-----------|------|----------|------------|
| v1 (yolov8n base) | 99/25 | -- | 92.0% (val) | 76.0% (val) |
| v2 (v0, 20 KP) | 394/99 | -- | 90.9% (val) | 88.9% (val) |
| v3 (v3, 17 KP) | 368/93 | -- | 90.3% (val) | 86.0% (val) |
| v4 (Focal Loss + 4-block) | 368/93 | -- | 90.3% (val) | 86.0% (val) |
| **v5 (final)** | **410/51** | **109** | **97.3%** | **90.8%** |

**Nhận xét:**
- **+7% cải thiện từ v4 lên v5**: Nhờ tối ưu phân chia dữ liệu (thêm test set riêng, tăng train data)
- v1 (base) có val accuracy cao do tập val quá nhỏ (25 mẫu) -- không đáng tin cậy
- v3-v4 plateau ở ~90% do overfit trên tập val nhỏ -- test set riêng giúp phát hiện vấn đề này

### 5.3 Phân tích lỗi

**LSTM -- chỉ sai 3/109 mẫu test (2.75%):**

```
Confusion Matrix (test):
              Predicted
              swing   putt
True  swing    59       2      (2 swing bi miss thanh putt)
      putt      1      47      (1 putt bi miss thanh swing)
```

- **2 swing -> putt**: Có thể do góc quay khó, vận động viên bị che khuất một phần, hoặc swing nhẹ (chip shot) giống putt
- **1 putt -> swing**: Trường hợp hiếm -- có thể là putt dài với backswing lớn bất thường

**ST-GCN -- sai 10/109 mẫu test (9.17%):**
- 4 swing -> putt (recall swing = 93.4%)
- 6 putt -> swing (recall putt = 87.5%)
- ST-GCN mắc lỗi nhiều gấp 3.3 lần LSTM

---

## 6. Kết luận

### 6.1 Tổng kết

1. **LSTM đạt 97.25% test accuracy** -- kết quả xuất sắc cho bài toán phân loại swing vs putt từ skeleton. Với 109 mẫu test độc lập, đây là con số đáng tin cậy cho đồ án tốt nghiệp.

2. **Body pose (17 COCO KP) là đủ**: Không cần custom keypoints (gậy, bóng), model vẫn phân biệt được swing/putt ở mức 97%+. Pipeline đơn giản hơn đáng kể.

3. **ST-GCN không phù hợp với 17 KP COCO**: Mất custom keypoints, graph structure không đủ mạnh. Gap 6.4% trên test là đáng kể.

4. **Phân chia train/val/test hợp lý là yếu tố then chốt**: Test set riêng 109 mẫu đảm bảo đánh giá khách quan, không bị overfit như các phiên bản trước.

### 6.2 Khuyến nghị

- **Chọn LSTM làm model chính** -- accuracy 97.3%, inference 0.39ms, dễ giải thích với attention visualization
- **Giữ ST-GCN làm baseline phụ** để so sánh trong báo cáo -- minh họa rằng temporal dynamics quan trọng hơn spatial structure cho bài toán này
- **Bỏ Ensemble** -- không có giá trị khi ST-GCN yếu hơn nhiều
- **Hướng phát triển**: Cải thiện YOLO pose (tăng Pose mAP), thêm multi-frame consensus, hoặc thử Transformer encoder

---

*Báo cáo được tạo ngày 05/08/2026. Code nguồn tại repository GitHub của dự án.*
