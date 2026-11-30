"""
data_pipeline/asr_data/eval_asr.py
[NGƯỜI B] Đánh giá toàn diện tầng Voice AI (Silero VAD + faster-whisper + Normalizer)
trên bộ 200 file trong asr_eval_manifest.jsonl:
- Raw WER (raw_text vs tts_text) & Normalized WER (normalized_text vs ref_text)
- Tách nhóm clean (140) / light (40) / heavy (20)
- Phân phối avg_logprob (min / p10 / mean / p90 / max) để chọn ngưỡng Guardrail
- Độ trễ trung bình latency_ms
- Xuất Top 10 câu có WER cao nhất ra data/asr_eval/eval_asr_errors.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import jiwer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_service.voice.vad_asr import VoiceASRService  # noqa: E402


DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data_pipeline" / "asr_data" / "asr_eval_manifest.jsonl"
DEFAULT_ERRORS_PATH = PROJECT_ROOT / "data" / "asr_eval" / "eval_asr_errors.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "asr_eval" / "eval_asr_report.json"


def clean_for_wer(text: str) -> str:
    """Chuẩn hóa nhẹ trước khi tính WER: chữ thường, bỏ dấu câu (giữ dấu chấm trong 4.5, TP.HCM)."""
    t = text.lower().strip()
    t = re.sub(r"[,?!;:\"'()\[\]{}]", " ", t)
    t = re.sub(r"(?<!\d)\.(?!\d|hcm)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_logprob_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    arr = np.array(values, dtype=np.float64)
    return {
        "count": len(values),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def evaluate(
    manifest_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    beam_size: int,
    limit: int | None = None,
) -> Dict[str, Any]:
    rows = [json.loads(line) for line in manifest_path.open("r", encoding="utf-8") if line.strip()]
    if limit is not None and limit > 0:
        rows = rows[:limit]

    print(
        f"[EVAL] Khởi tạo faster-whisper model='{model_name}' "
        f"(device={device}, compute_type={compute_type}, beam_size={beam_size})..."
    )
    asr = VoiceASRService(
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
    )

    # Warm-up model để không tính thời gian tải model vào latency câu đầu tiên
    if rows:
        _ = asr.transcribe_file(PROJECT_ROOT / rows[0]["audio_path"])

    records: List[Dict[str, Any]] = []
    by_noise: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    print(f"[EVAL] Bắt đầu chấm điểm {len(rows)} file audio...")
    for idx, row in enumerate(rows, start=1):
        wav_path = PROJECT_ROOT / row["audio_path"]
        res = asr.transcribe_file(wav_path)

        tts_clean = clean_for_wer(row["tts_text"])
        raw_clean = clean_for_wer(res.raw_text)
        ref_clean = clean_for_wer(row["ref_text"])
        norm_clean = clean_for_wer(res.normalized_text)

        raw_wer = float(jiwer.wer(tts_clean, raw_clean)) if tts_clean else 0.0
        norm_wer = float(jiwer.wer(ref_clean, norm_clean)) if ref_clean else 0.0

        item = {
            "id": row["id"],
            "audio_path": row["audio_path"],
            "noise_level": row["noise_level"],
            "snr_db": row.get("snr_db"),
            "target_tool": row["target_tool"],
            "tags": row.get("tags", []),
            "tts_text": row["tts_text"],
            "raw_text": res.raw_text,
            "ref_text": row["ref_text"],
            "normalized_text": res.normalized_text,
            "applied_normalizations": res.applied_normalizations,
            "raw_wer": round(raw_wer, 4),
            "norm_wer": round(norm_wer, 4),
            "avg_logprob": res.avg_logprob,
            "no_speech_prob": res.no_speech_prob,
            "latency_ms": res.latency_ms,
        }
        records.append(item)
        by_noise[row["noise_level"]].append(item)

        if idx % 20 == 0 or idx == len(rows):
            cur_mean_wer = float(np.mean([r["norm_wer"] for r in records]))
            cur_mean_lat = float(np.mean([r["latency_ms"] for r in records]))
            print(
                f"      -> Tiến độ {idx}/{len(rows)} | "
                f"Norm WER tạm tính: {cur_mean_wer:.2%} | Latency TB: {cur_mean_lat:.0f} ms",
                flush=True,
            )

    def _group_wer(items: List[Dict[str, Any]], ref_key: str, hyp_key: str) -> float:
        refs = [clean_for_wer(x[ref_key]) for x in items]
        hyps = [clean_for_wer(x[hyp_key]) for x in items]
        return round(float(jiwer.wer(refs, hyps)), 4) if refs else 0.0

    summary_by_noise: Dict[str, Any] = {}
    for level in ("clean", "light", "heavy"):
        grp = by_noise.get(level, [])
        if not grp:
            continue
        summary_by_noise[level] = {
            "count": len(grp),
            "raw_wer": _group_wer(grp, "tts_text", "raw_text"),
            "norm_wer": _group_wer(grp, "ref_text", "normalized_text"),
            "avg_logprob": compute_logprob_stats([x["avg_logprob"] for x in grp]),
            "mean_latency_ms": round(float(np.mean([x["latency_ms"] for x in grp])), 1),
        }

    overall = {
        "model_name": model_name,
        "device": device,
        "compute_type": compute_type,
        "beam_size": beam_size,
        "total_samples": len(records),
        "overall_raw_wer": _group_wer(records, "tts_text", "raw_text"),
        "overall_norm_wer": _group_wer(records, "ref_text", "normalized_text"),
        "mean_latency_ms": round(float(np.mean([x["latency_ms"] for x in records])), 1),
        "p90_latency_ms": round(float(np.percentile([x["latency_ms"] for x in records], 90)), 1),
        "by_noise": summary_by_noise,
    }

    top10_errors = sorted(records, key=lambda x: x["norm_wer"], reverse=True)[:10]

    DEFAULT_ERRORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_ERRORS_PATH.write_text(
        json.dumps({"summary": overall, "top10_errors": top10_errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    DEFAULT_REPORT_PATH.write_text(
        json.dumps({"summary": overall, "results": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n================ BÁO CÁO ĐÁNH GIÁ ASR (VÒNG 1) ================")
    print(f"Model: {model_name} ({device}, {compute_type}, beam={beam_size}) | Mẫu: {len(records)}")
    print(f"Overall Raw WER        : {overall['overall_raw_wer']:.2%}")
    print(f"Overall Normalized WER : {overall['overall_norm_wer']:.2%}")
    print(f"Latency TB / P90       : {overall['mean_latency_ms']:.0f} ms / {overall['p90_latency_ms']:.0f} ms")
    print("\n--- Phân tách theo mức nhiễu ---")
    for level, stats in summary_by_noise.items():
        lp = stats["avg_logprob"]
        print(
            f"  [{level:5s}] n={stats['count']:3d} | Raw WER={stats['raw_wer']:.2%} | "
            f"Norm WER={stats['norm_wer']:.2%} | avg_logprob(min/p10/mean/p90)="
            f"{lp['min']}/{lp['p10']}/{lp['mean']}/{lp['p90']} | lat={stats['mean_latency_ms']:.0f}ms"
        )
    print(f"\nĐã xuất Top 10 lỗi cao nhất tại: {DEFAULT_ERRORS_PATH}")
    print(f"Đã xuất báo cáo chi tiết tại   : {DEFAULT_REPORT_PATH}")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm WER & avg_logprob trên 200 file audio ASR")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--model", default="small", help="Model faster-whisper (base, small, medium, large-v3-turbo)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số file để test nhanh")
    args = parser.parse_args()

    evaluate(
        manifest_path=Path(args.manifest),
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
