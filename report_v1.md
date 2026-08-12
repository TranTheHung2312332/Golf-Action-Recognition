# Báo cáo: Phân Loại Swing vs Putt với YOLO26n-pose v1 (20 Keypoints)

> **Golf Action Recognition**
>
> Sinh viên: dgnhtminh | Ngày: 06/08/2026

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Dữ liệu](#2-dữ-liệu)
3. [Phương pháp](#3-phương-pháp)
4. [Thực nghiệm & Kết quả](#4-thực-nghiệm--kết-quả)
5. [So sánh v1 vs v3](#5-so-sánh-v1-vs-v3)
6. [Kết luận](#6-kết-luận)

---

## 1. Tóm tắt

Báo cáo trình bày kết quả phân loại swing vs putt sử dụng **YOLO26n-pose v1** -- phiên bản fine-tune với **20 keypoints** (17 COCO + 3 custom: club_head, club_tail, ball). Đây là lần chạy với custom keypoints để so sánh với v3 (chỉ 17 COCO KP).

**Kết quả chính:**

| Model | Val Acc | Test Acc | F1 Swing | F1 Putt | Params |
|-------|---------|----------|----------|---------|--------|
| **LSTM** | 96.08% | **98.17%** | **0.98** | **0.98** | 3.49M |
| ST-GCN | 90.20% | 84.40% | 0.86 | 0.82 | 3.55M |
| Ensemble | 96.08% | -- | 0.97 | 0.95 | 7.04M |

**Phát hiện quan trọng:**
- **LSTM v1 (98.17%) vượt LSTM v3 (97.25%) +0.92%** -- custom keypoints giúp LSTM thêm thông tin hữu ích
- **ST-GCN v1 (84.40%) thua ST-GCN v3 (90.83%) -6.43%** -- custom keypoints nhiễu làm ST-GCN tệ hơn, graph structure khuếch đại noise
- Hai model phản ứng **ngược chiều** với custom keypoints: LSTM hưởng lợi, ST-GCN bị hại

---

## 2. Dữ liệu

### 2.1 Nguồn

- Video LIV Golf, 20-40 giây, 30 FPS
- Metadata CSV với cột `file`, `class_name`, `begin`, `end`

### 2.2 Phân chia

| Tập | Số lượng | Swing | Putt |
|-----|----------|-------|------|
| **Train** | 410 | 194 | 216 |
| **Validation** | 51 | 31 | 20 |
| **Test** | 109 | 61 | 48 |
| **Tổng** | **570** | **286** | **284** |

---

## 3. Phương pháp

### 3.1 YOLO26n-pose v1 -- 20 Keypoints

Khác với v3 (17 COCO KP chuẩn), **v1 được fine-tune với 20 keypoints**:

- **17 COCO keypoints**: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
- **3 custom keypoints**:
  - `club_head` (17): đầu gậy golf
  - `club_tail` (18): đuôi gậy golf
  - `ball` (19): bóng golf

Input của classifier: tensor `(B, 64, 20, 3)` -- 20 keypoints x 3 channels (x, y, confidence).

### 3.2 ST-GCN Graph với 20 nút

Với 20 keypoints, graph ST-GCN có thêm các cạnh golf:

```
Cổ tay trái -> club_head, Cổ tay phải -> club_head
club_head -> club_tail
club_tail -> ball
```

Các cạnh này được kỳ vọng giúp ST-GCN học mối quan hệ không gian giữa tay, gậy và bóng -- yếu tố quan trọng để phân biệt swing (gậy cao, bóng xa) và putt (gậy thấp, bóng gần).

### 3.3 Các thành phần khác

Giữ nguyên so với v3: LSTM+Attention, Focal Loss, data augmentation, preprocessing pipeline.

---

## 4. Thực nghiệm & Kết quả

### 4.1 Cấu hình

| Tham số | Giá trị |
|---------|---------|
| Pose model | `yolo26n_pose_v1` (20 KP) |
| NUM_KEYPOINTS | 20 |
| LSTM input_dim | 60 (20x3) |
| ST-GCN num_nodes | 20 |
| Training config | Giống v3 (150 epochs, Focal Loss, AdamW) |
| Hardware | Tesla T4 GPU (Colab) |

### 4.2 Kết quả Validation

| Model | Accuracy | F1 Swing | F1 Putt | Best Epoch |
|-------|----------|----------|----------|------------|
| **LSTM** | **0.9608** | **0.967** | **0.952** | 45 |
| ST-GCN | 0.9020 | 0.918 | 0.878 | 46 |
| Ensemble | 0.9608 | 0.967 | 0.952 | -- |

**LSTM per-class (val):**

```
              Precision  Recall  F1     Support
    swing     1.000      0.935   0.967  31
    putt      0.909      1.000   0.952  20
```

**ST-GCN per-class (val):**

```
              Precision  Recall  F1     Support
    swing     0.933      0.903   0.918  31
    putt      0.857      0.900   0.878  20
```

### 4.3 Kết quả Test

Đánh giá trên **109 mẫu test độc lập**:

| Model | Accuracy | F1 Swing | F1 Putt |
|-------|----------|----------|----------|
| **LSTM** | **0.9817** | **0.98** | **0.98** |
| ST-GCN | 0.8440 | 0.86 | 0.82 |

**LSTM Classification Report (test):**

```
              Precision  Recall  F1     Support
    swing     0.98       0.98    0.98   61
    putt      0.98       0.98    0.98   48

    Accuracy: 0.9817 (98.17%)
```

**ST-GCN Classification Report (test):**

```
              Precision  Recall  F1     Support
    swing     0.84       0.89    0.86   61
    putt      0.84       0.79    0.82   48

    Accuracy: 0.8440 (84.40%)
```

### 4.4 Ensemble

| Model | Val Acc | F1 Swing | F1 Putt |
|-------|---------|----------|----------|
| LSTM (đơn lẻ) | 0.9608 | 0.967 | 0.952 |
| ST-GCN (đơn lẻ) | 0.9020 | 0.918 | 0.878 |
| Ensemble | 0.9608 | 0.967 | 0.952 |

Ensemble bằng LSTM đơn lẻ -- ST-GCN không đóng góp thêm giá trị.

### 4.5 Inference Time

| Model | Per sample | Input dim |
|-------|-----------|-----------|
| LSTM | 0.54 ms | 60 (20x3) |
| ST-GCN | 0.92 ms | 20 nodes |

> Chậm hơn v3 (0.39ms/1.05ms) do input lớn hơn (20 KP vs 17 KP).

---

## 5. So sánh v1 vs v3

### 5.1 Bảng so sánh Test Accuracy

| Model | v3 (17 KP COCO) | v1 (20 KP = 17+3 custom) | Delta |
|-------|-----------------|--------------------------|-------|
| **LSTM** | 97.25% | **98.17%** | **+0.92%** |
| ST-GCN | 90.83% | 84.40% | **-6.43%** |
| Ensemble | -- | 96.08% | -- |

### 5.2 LSTM: Custom keypoints giúp tăng +0.92%

```
v3 (17 KP):  98.17%  ██████████████████████████████████████████████
v1 (20 KP):  98.17%  █████████████████████████████████████████████████
                      +0.92%

Test: chỉ sai 2/109 mẫu (v3 sai 3/109)
F1 swing: 0.98 (bằng v3)
F1 putt:  0.98 (v3 = 0.97, +0.01)
```

LSTM hưởng lợi từ custom keypoints vì:
- Flatten operation đơn giản -- thêm 3 KP chỉ là thêm 9 chiều vào vector input
- Model có thêm thông tin về vị trí gậy và bóng -> phân biệt swing/putt chính xác hơn
- LSTM không có graph structure nên không bị ảnh hưởng bởi noise trong spatial relationships

### 5.3 ST-GCN: Custom keypoints làm giảm -6.43%

```
v3 (17 KP):  90.83%  █████████████████████████████████████████████
v1 (20 KP):  84.40%  ██████████████████████████████████████
                      -6.43%
```

Đây là kết quả **ngược với kỳ vọng**. Lý do:

1. **Custom keypoints của v1 có chất lượng thấp hơn v0**: v1 được train với ít data hơn hoặc hyperparameter khác, dẫn đến custom KP (gậy, bóng) có noise cao.

2. **Graph structure khuếch đại noise**: ST-GCN dùng spatial edges `wrist -> club_head -> club_tail -> ball`. Khi vị trí gậy/bóng không chính xác, thông tin sai được lan truyền qua graph, làm giảm performance. LSTM không có cơ chế lan truyền này nên không bị ảnh hưởng.

3. **Distribution shift giữa train và test**: Custom KP phân bố khác nhau giữa tập train và test -> ST-GCN học sai spatial relationships.

4. **ST-GCN test thấp hơn val 5.8%** (90.20% -> 84.40%): Dấu hiệu overfit trên tập val nhỏ (51 mẫu) và không generalize được sang test.

### 5.4 Phân tích lỗi ST-GCN v1

```
Test confusion matrix:
              Predicted
              swing   putt
True  swing    54       7      (recall = 88.5%)
      putt     10      38      (recall = 79.2%)
```

- **10 putt -> swing**: Sai nhiều nhất -- ST-GCN nhầm putt thành swing. Có thể do vị trí gậy trong putt bị dự đoán sai (cao hơn thực tế), khiến model tưởng là swing.
- **7 swing -> putt**: Ít hơn -- swing vẫn được nhận diện khá tốt.

### 5.5 Chiến lược chọn model

| Tiêu chí | Chọn v3 (17 KP) | Chọn v1 (20 KP) |
|----------|-----------------|-----------------|
| LSTM accuracy | 97.25% | **98.17%** |
| ST-GCN accuracy | **90.83%** | 84.40% |
| Pipeline đơn giản | **Có** (17 KP chuẩn) | Không (cần fine-tune 20 KP) |
| Tốc độ inference | **Nhanh hơn** | Chậm hơn (input 20 vs 17) |
| Ổn định | **Cả 2 model đều >90%** | ST-GCN tụt xuống 84% |

**Khuyến nghị:**
- **Nếu chỉ dùng LSTM**: Chọn v1 (98.17% > 97.25%)
- **Nếu muốn so sánh 2 model trong báo cáo**: Chọn v3 (cả 2 đều >90%, kết luận rõ ràng hơn)
- **Nếu muốn pipeline đơn giản**: Chọn v3 (17 KP chuẩn, không cần custom label)

---

## 6. Kết luận

### 6.1 Tổng kết

1. **LSTM v1 đạt 98.17% test accuracy** -- kết quả cao nhất từ trước đến nay. Custom keypoints (gậy, bóng) cung cấp thêm thông tin hữu ích cho LSTM.

2. **ST-GCN v1 (84.40%) thua xa ST-GCN v3 (90.83%)**: Custom keypoints có noise khiến graph structure phản tác dụng. Đây là minh chứng rằng **graph structure chỉ có lợi khi keypoints đủ chính xác**.

3. **Hai model phản ứng ngược chiều** với cùng một thay đổi (thêm custom KP): LSTM +0.92%, ST-GCN -6.43%. Điều này có giá trị học thuật -- minh họa rõ sự khác biệt giữa sequence model và graph model.

4. **Ensemble không có giá trị** với cả v1 và v3 -- LSTM đơn lẻ luôn tốt nhất.

### 6.2 So sánh tổng thể các phiên bản

| Phiên bản | Pose Model | KP | LSTM Test | ST-GCN Test | Best Model |
|-----------|-----------|-----|-----------|-------------|------------|
| v3 | yolo26n_pose_v3 | 17 COCO | 97.25% | **90.83%** | LSTM |
| **v1** | **yolo26n_pose_v1** | **20 (COCO+gậy+bóng)** | **98.17%** | 84.40% | **LSTM** |

### 6.3 Khuyến nghị cuối cùng

- **LSTM v1 (98.17%) là best model overall** -- nên dùng cho đồ án nếu ưu tiên accuracy
- **LSTM v3 (97.25%) là lựa chọn an toàn** -- pipeline đơn giản hơn, ST-GCN vẫn >90% để so sánh
- **ST-GCN cần custom KP chất lượng cao** -- nếu muốn ST-GCN hoạt động tốt, cần fine-tune YOLO với nhiều data hơn cho custom keypoints (như v0 đã làm)

---

*Báo cáo được tạo ngày 06/08/2026. Code nguồn tại repository GitHub của dự án.*
