# Golf action pipeline

Pipeline production của **Baseline 3.2b**: nhận video chunk, tìm scene có cú đánh hợp lệ và trả nhãn `swing` hoặc `putt` kèm timestamp và confidence. Cấu hình mặc định là **direct gate** vì kết quả end-to-end trên test ổn định hơn score fusion.

## Pipeline

```text
video
  -> YOLO golfer detector + ByteTrack (10 FPS)
  -> SimCC20 pose v1.2 (20 keypoint)
  -> track stitching + duration filter
  -> LSTM swing/putt classifier (linear resample 20 FPS, 64 frame)
  -> stroke gate v1.3
  -> direct gate + classifier threshold
  -> loại candidate overlap, giữ candidate xuất hiện đầu tiên
  -> JSON / MP4 clips
```

Các thay đổi chính so với Baseline 3b:

- YOLO chỉ dùng bbox và track ID; pose được dự đoán riêng bằng SimCC20.
- Classifier dùng linear interpolation ở 20 FPS và keypoint threshold `0.01`.
- Stroke gate dùng tọa độ chuẩn hóa theo bbox, confidence hiệu chỉnh theo `q90` của từng joint và central-difference velocity liên tục có confidence weight.
- Checkpoint metadata được kiểm tra khi khởi tạo; pipeline dừng ngay nếu model và preprocessing không cùng contract.
- Direct gate là mặc định: gate threshold lấy từ checkpoint (`0.4518553615`), sau đó dùng classifier confidence threshold `0.85`.
- Nếu hai candidate đầu ra overlap, chỉ candidate có thời điểm bắt đầu sớm hơn được giữ lại.

## Cấu trúc dự án

```text
.
├── main.py
├── src/golf_action/
│   ├── cli.py
│   ├── config.py
│   ├── models.py
│   └── pipeline.py
├── configs/
│   └── bytetrack_10fps.yaml
├── models/
│   ├── pose/
│   │   ├── yolo/best.pt       # detector/tracker
│   │   └── simcc/best.pt      # SimCC20 pose v1.2
│   ├── clf/best.pt             # LSTM swing/putt
│   └── stroke_gate/best.pt     # stroke gate v1.3
├── notebooks/
│   ├── baseline_2_2.ipynb
│   └── baseline_3_2b.ipynb
├── runtime/
│   ├── cache/
│   └── outputs/
├── test_videos/
└── tests/
```

Mã production nằm trong `src/`; notebook chỉ là artefact nghiên cứu. `main.py` tự thêm `src` vào Python path, vì vậy không cần build `.exe` hoặc chạy `pip install -e .`.

## Cài dependency CUDA

Khuyến nghị Python 3.11 hoặc 3.12. Virtual environment không bắt buộc; có thể dùng Python, Conda hoặc container đã provision trên server.

```powershell
python -m pip install -r requirements-cuda.txt
```

`requirements-cuda.txt` pin `torch==2.11.0+cu128` và `torchvision==0.26.0+cu128`. Kiểm tra CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Pipeline mặc định dùng `cuda:0` và không âm thầm fallback toàn bộ pipeline sang CPU. Riêng SimCC ưu tiên FP16; nếu một batch sinh `NaN/Inf` trên GPU đời cũ, batch đó tự chạy lại bằng CUDA FP32.

## Chạy một video

```powershell
python main.py single --input test_videos/chunk_000.mp4
```

Output mặc định: `runtime/outputs/chunk_000.json`. Có thể chỉ định file và render clip:

```powershell
python main.py single `
  --input test_videos/chunk_000.mp4 `
  --output runtime/outputs/chunk_000_result.json `
  --save-clips
```

`--save-clips` yêu cầu `ffmpeg` có trên `PATH`.

## Chạy batch

Pipeline load model một lần rồi xử lý tuần tự các video:

```powershell
python main.py batch `
  --input-dir test_videos `
  --output-dir runtime/outputs
```

Các tùy chọn thường dùng:

```powershell
python main.py batch --input-dir test_videos --recursive
python main.py batch --input-dir test_videos --pattern "chunk_0*.mp4"
python main.py batch --input-dir test_videos --fail-fast
```

Batch tạo một JSON cho mỗi video và `batch_summary.json`. Các định dạng được hỗ trợ: `.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`.

## Tham số model và strategy

```text
--detector-model models/pose/yolo/best.pt
--pose-model models/pose/simcc/best.pt
--classifier-model models/clf/best.pt
--gate-model models/stroke_gate/best.pt
--tracker configs/bytetrack_10fps.yaml
--strategy direct_gate       mặc định, cấu hình production đã chọn
--strategy score_fusion      cấu hình so sánh từ Baseline 3.2b
--runtime-dir runtime        chứa chung cache/ và outputs/
--device cuda:0
--no-cache
--save-clips
```

Hai preset từ notebook:

| Strategy | Gate | Score | Threshold |
|---|---:|---|---:|
| `direct_gate` (mặc định) | `stroke_probability >= 0.4518553615` | `classifier_confidence` | `0.85` |
| `score_fusion` | không lọc trực tiếp | `0.1875 × pose + 0.5625 × classifier + 0.25 × stroke` | `0.90` |

Direct gate đạt test end-to-end precision `0.8899`, recall `0.7823`, F1 `0.8326`. Score fusion đạt precision cao hơn (`0.9381`) nhưng recall thấp hơn (`0.7339`) và F1 `0.8235`; vì vậy repo chọn direct gate theo quyết định triển khai.

CPU chỉ nên dùng để debug:

```powershell
python main.py single --input test_videos/chunk_000.mp4 --device cpu
```

## Input/output contract

Single mode nhận đúng một video và tạo một JSON. `candidates: []` là kết quả hợp lệ khi chunk không chứa cú đánh.

```json
{
  "schema_version": "1.0",
  "input": {
    "filename": "chunk_046.mp4",
    "duration_seconds": 31.933333
  },
  "pipeline": {
    "strategy": "direct_gate",
    "device": "cuda:0",
    "models": {
      "detector": ".../models/pose/yolo/best.pt",
      "pose": ".../models/pose/simcc/best.pt",
      "classifier": ".../models/clf/best.pt",
      "stroke_gate": ".../models/stroke_gate/best.pt"
    }
  },
  "candidates": [
    {
      "id": "candidate_000",
      "start_seconds": 0.066667,
      "end_seconds": 6.066667,
      "label": "swing",
      "score": 0.99988532,
      "classifier_confidence": 0.99988532,
      "stroke_probability": 0.968876
    }
  ],
  "diagnostics": {
    "candidate_count": 1,
    "overlap_suppressed_count": 0,
    "real_time_factor": 0.600929
  }
}
```

Sau threshold, candidate được sắp theo thời gian. Nếu interval overlap, pipeline giữ candidate đầu tiên và tăng `diagnostics.overlap_suppressed_count`. Hai interval chỉ chạm biên không bị xem là overlap.

## Cache

Cache stage detector/tracking/pose nằm trong `runtime/cache/`. Cache key phụ thuộc vào:

- video nguồn;
- YOLO detector, SimCC pose và ByteTrack config;
- detector confidence/image size/tracking FPS;
- SimCC version, input size và crop factor.

Thay video, model hoặc preprocessing sẽ tự vô hiệu hóa cache cũ. Classifier và stroke gate luôn chạy lại, nên cập nhật hai checkpoint này không cần xóa pose cache thủ công.

## Kiểm thử

```powershell
python -m pytest -q
python main.py --help
python main.py single --help
python main.py batch --help
```
