# BÁO CÁO NGHIỆM THU TẦNG VOICE AI (ASR VÒNG 2)

* **Ngày đo:** 28/11/2026
* **Tập đánh giá:** 200 file WAV 16kHz mono (`data_pipeline/asr_data/asr_eval_manifest.jsonl`) — `140` sạch (`clean`), `40` nhiễu nhẹ (`light`, SNR 15–20 dB), `20` nhiễu nặng (`heavy`, SNR 0–5 dB).
* **Môi trường chạy chấm điểm:** Google Colab NVIDIA T4 GPU (`device="cuda"`, `compute_type="float16"`, `beam_size=1`).
* **Bộ chuẩn hóa (`ai_service/voice/normalizer.py`):** Đạt **200/200 (100.0%)** exact match trên tập chuẩn `tts_text → ref_text`.

---

## 1. Bảng so sánh Model & Quality Gate (Mục 5.5)

| Tiêu chí đánh giá | Ngưỡng Quality Gate | `faster-whisper small` (Vòng 1) | **`faster-whisper large-v3-turbo` (Vòng 2 — ĐÃ CHỐT)** | Kết luận |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Raw WER (200 file)** | — | 33.36% | **24.35%** | Giảm -9.01% |
| **Overall Normalized WER (200 file)** | — | 21.26% | **10.65%** | Giảm -13.70% nhờ `normalizer.py` |
| **WER Audio sạch (`clean`, n=140)** | `≤ 10.0%` | 17.11% | **`9.20%`** | **ĐẠT CHUẨN** |
| **WER Nhiễu nhẹ (`light`, n=40)** | `≤ 18.0%` | 22.81% | **`10.39%`** | **VƯỢT CHUẨN** |
| **WER Nhiễu nặng (`heavy`, n=20)** | *(test bắt nhiễu)* | 48.71% | **`21.98%`** | Ổn định cao |
| **Độ trễ trung bình / P90 (GPU T4)** | `≤ 1000 ms` | 184 ms / 227 ms | **`349 ms` / `370 ms`** | **VƯỢT CHUẨN (~3x)** |

---

## 2. Phân phối `avg_logprob` trên `large-v3-turbo` (200 file)

| Nhóm nhiễu | Số lượng | `min` | `p10` | `mean` | `p90` | Latency TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean`** | 140 | `-0.6878` | `-0.3206` | `-0.2293` | `-0.1600` | `348 ms` |
| **`light`** | 40 | `-0.4535` | `-0.3417` | `-0.2543` | `-0.1803` | `353 ms` |
| **`heavy`** | 20 | `-0.6137` | `-0.4838` | `-0.2793` | `-0.1472` | `348 ms` |

### Đề xuất mốc `avg_logprob` tạm thời cho `configs/policies.yaml` (Người A)
* `high`: **`-0.35`** (90%+ câu sạch & nhiễu nhẹ vượt mốc này)
* `medium`: **`-0.45`** (vùng cảnh báo nhẹ / xác nhận ngầm)
* `low`: **`-0.50`** (kích hoạt nhánh hỏi lại `CLARIFY` cho vùng nhiễu nặng; sẽ chốt lần cuối sau khi thu 25 câu mic thật ngày 01/12).

---

## 3. Các cải tiến đã chốt trong Vòng 2 (`c34c16e`)
1. **Triệt tiêu lỗi lặp vô hạn (`hallucination loop`)** trên `vad_asr.py` bằng `temperature=(0.0, 0.2)`, `compression_ratio_threshold=2.2`, `repetition_penalty=1.1`, `no_repeat_ngram_size=3`.
2. **Tự động chọn thiết bị (Auto GPU/CPU):** Tự chạy `large-v3-turbo` (`float16`) khi phát hiện CUDA GPU và tự fallback sang `small` (`int8`) khi chạy CPU local.
3. **Bổ sung quy tắc thực tế vào `configs/slang_mapping.yaml`:** Hỗ trợ số lẻ dạng chữ số (`1 triệu 2 → 1200000`, `1 củ 8 → 1800000`), các biến thể nghe nhầm (`củ → cụ/cu/cũ/của`, `cành → trành/cạnh`, `rưỡi → rửa`) và tên thương hiệu/size.
