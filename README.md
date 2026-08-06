# Golf action pipeline

Pipeline production của Baseline 3: nhận video chunk, tìm scene có cú đánh hợp lệ và trả nhãn `swing` hoặc `putt` kèm timestamp và confidence.

## Cấu trúc dự án

```text
.
├── main.py                     # entrypoint chạy trực tiếp
├── src/golf_action/
│   ├── cli.py                  # single/batch command
│   ├── config.py               # tham số Baseline 3
│   ├── models.py               # LSTM classifier và Stroke MIL
│   └── pipeline.py             # pipeline end-to-end
├── configs/
│   └── bytetrack_10fps.yaml
├── models/
│   ├── pose/best.pt
│   ├── clf/best.pt
│   └── stroke_gate/best.pt
├── runtime/
│   ├── cache/                  # toàn bộ pose/tracking cache
│   └── outputs/                # JSON và batch summary mặc định
├── test_videos/
├── tests/
└── notebooks/                  # artefact nghiên cứu, không dùng lúc inference
```

Mã nguồn chỉ nằm trong `src/`. `main.py` tự thêm `src` vào Python path, vì vậy không cần cài package bằng `pip install -e` và không cần dùng file `.exe`.

## Cài dependency CUDA

Python 3.11 hoặc 3.12 được khuyến nghị. Virtual environment không bắt buộc; có thể dùng trực tiếp Python/Conda/container đã được provision cho server.

GPU hiện tại dùng driver hỗ trợ CUDA 12.8. Cài dependency bằng:

```powershell
python -m pip install -r requirements-cuda.txt
```

File CUDA pin `torch==2.11.0+cu128` và `torchvision==0.26.0+cu128` từ index chính thức của PyTorch để tránh `pip` vô tình cài bản CPU.

Kiểm tra môi trường:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

`torch.cuda.is_available()` phải là `True`. Pipeline mặc định dùng `cuda:0` và sẽ dừng với thông báo rõ ràng nếu bản PyTorch không có CUDA; không có cơ chế âm thầm fallback sang CPU.

## Chạy một video

Đầu vào là một file video. Nếu không truyền `--output`, JSON được ghi vào `runtime/outputs/<video>.json`.

```powershell
python main.py single --input test_videos/chunk_000.mp4
```

Chỉ định output:

```powershell
python main.py single `
  --input test_videos/chunk_000.mp4 `
  --output runtime/outputs/chunk_000_result.json
```

## Chạy batch

Batch mode load model một lần rồi xử lý tuần tự toàn bộ video trong thư mục:

```powershell
python main.py batch `
  --input-dir test_videos `
  --output-dir runtime/outputs
```

Tìm cả thư mục con:

```powershell
python main.py batch --input-dir test_videos --recursive
```

Chạy một subset theo glob:

```powershell
python main.py batch --input-dir test_videos --pattern "chunk_0*.mp4"
```

Mặc định batch tiếp tục khi một video lỗi. Dùng `--fail-fast` nếu muốn dừng ngay. Kết quả tổng hợp luôn nằm tại `batch_summary.json` trong output directory.

Các định dạng được nhận: `.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`.

## Tham số chung

```text
--runtime-dir PATH       thư mục chung chứa cache/ và outputs/
--device cuda:0          GPU inference; có thể đổi cuda:1...
--strategy score_fusion  cấu hình Baseline 3 mặc định
--strategy direct_gate   biến thể dùng gate threshold trực tiếp
--no-cache               tắt pose/tracking cache
--save-clips             render từng candidate, yêu cầu ffmpeg
--pattern GLOB           lọc input trong batch mode
```

Chỉ dùng CPU để debug chức năng:

```powershell
python main.py single --input test_videos/chunk_000.mp4 --device cpu
```

## Input/output contract

Single mode nhận đúng một video và tạo đúng một JSON. `candidates: []` là kết quả hợp lệ khi chunk không chứa cú đánh.

```json
{
  "schema_version": "1.0",
  "input": {
    "filename": "chunk_000.mp4",
    "duration_seconds": 27.67
  },
  "pipeline": {
    "device": "cuda:0",
    "runtime": {
      "torch_version": "2.11.0+cu128",
      "cuda_runtime": "12.8",
      "gpu_name": "NVIDIA GPU"
    }
  },
  "candidates": [
    {
      "id": "candidate_000",
      "start_seconds": 0.066667,
      "end_seconds": 6.766667,
      "label": "swing",
      "score": 0.9914,
      "classifier_confidence": 0.9669,
      "stroke_probability": 0.9995
    }
  ],
  "diagnostics": {
    "candidate_count": 1,
    "real_time_factor": 0.42
  }
}
```

Batch mode tạo một JSON cùng schema cho mỗi video và một `batch_summary.json` gồm input, output, status, số candidate, thời gian xử lý và RTF của từng file. Nếu hai video ở thư mục con có cùng tên, output tự thêm hash để không ghi đè.

Sau bước score threshold, candidate được sắp theo thời gian. Nếu hai interval overlap, pipeline giữ candidate xuất hiện đầu tiên và bỏ candidate sau; các interval chỉ chạm biên hoặc không overlap vẫn được giữ. Số candidate bị bỏ được ghi tại `diagnostics.overlap_suppressed_count`.

## Cache

Mọi cache mặc định nằm trong `runtime/cache/`. Cache key phụ thuộc vào:

- đường dẫn, kích thước và thời gian sửa video;
- pose checkpoint;
- ByteTrack config;
- pose confidence, image size và target FPS.

Do đó thay video/model/tracker sẽ tự vô hiệu hóa cache cũ. Cache chỉ chứa pose/tracking; classifier và stroke gate vẫn chạy lại.

## Kiểm thử

```powershell
python -m pytest -q
python main.py --help
python main.py single --help
python main.py batch --help
```

Stroke gate dùng preprocessing của Baseline 3b (`stroke_v1_2`): tọa độ tương đối theo tâm/tỷ lệ cơ thể, rolling median vị trí 3 frame, rolling median scale 5 frame và central-difference velocity có confidence mask. Pipeline mặc định dùng cấu hình chọn trên validation của `baseline_3b.ipynb`: `0.1875 × pose_confidence + 0.5625 × classifier_confidence + 0.25 × stroke_probability`, threshold `0.80`. Direct-gate threshold là `0.49907925724983215`.
