"""
data_pipeline/asr_data/gen_asr_audio.py
[NGƯỜI B] Kiểm duyệt 5 nguyên tắc trên 200 câu lệnh nguồn (raw_commands.jsonl),
sinh 200 file WAV 16kHz mono PCM_16 bằng Edge-TTS + ffmpeg (tương thích Python 3.13),
trộn nhiễu nhẹ/nặng theo cấu hình configs/asr_datagen.yaml và xuất asr_eval_manifest.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import yaml

random.seed(42)
np.random.seed(42)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_ffmpeg_exe() -> str:
    """Ưu tiên ffmpeg trên PATH; nếu chưa có thì dùng binary đi kèm imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    import imageio_ffmpeg  # type: ignore

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio_to_pcm16_float(
    audio_path: str | Path,
    sample_rate: int,
    ffmpeg_exe: str,
    atempo: float | None = None,
) -> np.ndarray:
    """Decode MP3/WAV bất kỳ sang mảng float32 [-1.0, 1.0] mono 16kHz bằng ffmpeg (không cần pydub/audioop)."""
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
    ]
    if atempo is not None and abs(atempo - 1.0) > 1e-3:
        cmd.extend(["-af", f"atempo={atempo:.3f}"])
    cmd.extend([
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg decode lỗi cho '{audio_path}': {err}")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


def jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def validate_commands(records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    """Kiểm duyệt tự động 5 nguyên tắc trước khi gọi Edge-TTS."""
    quotas = cfg["quotas"]
    constraints = cfg["constraints"]

    # 1. Kiểm tra trường bắt buộc trên từng dòng
    for idx, r in enumerate(records, start=1):
        for field in ("target_tool", "tts_text", "ref_text", "tags"):
            assert field in r and r[field] is not None, f"Dòng {idx} thiếu trường '{field}'"
        assert str(r["tts_text"]).strip() and str(r["ref_text"]).strip(), f"Dòng {idx} có văn bản rỗng"

    # 2. Kiểm tra quota 6 nhóm
    counts = Counter(r["target_tool"] for r in records)
    for tool, expected in quotas.items():
        actual = counts.get(tool, 0)
        assert actual == expected, f"Sai quota '{tool}': cần {expected}, hiện có {actual}"

    # 3. Kiểm tra tỷ lệ tiếng lóng, code-switching và số lượng câu thiếu thông tin
    total = len(records)
    slang_count = sum("slang_price" in r.get("tags", []) for r in records)
    cs_count = sum("code_switch" in r.get("tags", []) for r in records)
    missing_count = sum("missing_info" in r.get("tags", []) for r in records)

    assert (slang_count / total) >= constraints["min_slang_price_ratio"], (
        f"Tiếng lóng giá mới đạt {slang_count}/{total} ({slang_count / total:.1%}), "
        f"cần >= {constraints['min_slang_price_ratio']:.0%}"
    )
    assert (cs_count / total) >= constraints["min_code_switch_ratio"], (
        f"Code-switching mới đạt {cs_count}/{total} ({cs_count / total:.1%}), "
        f"cần >= {constraints['min_code_switch_ratio']:.0%}"
    )
    assert missing_count >= constraints["min_missing_info_count"], (
        f"Số câu thiếu thông tin mới đạt {missing_count}, cần >= {constraints['min_missing_info_count']}"
    )

    # 4. Kiểm tra trùng lặp cấu trúc câu
    max_sim = constraints["max_jaccard_similarity"]
    for i in range(total):
        for j in range(i + 1, total):
            sim = jaccard_similarity(records[i]["tts_text"], records[j]["tts_text"])
            if sim > max_sim:
                raise ValueError(
                    f"Phát hiện 2 câu quá giống nhau (Jaccard={sim:.2f}):\n"
                    f"  - [{i + 1}] {records[i]['tts_text']}\n"
                    f"  - [{j + 1}] {records[j]['tts_text']}"
                )

    print(
        f"[OK] Đạt chuẩn {total} câu | "
        f"Tiếng lóng: {slang_count} ({slang_count / total:.1%}) | "
        f"Code-switch: {cs_count} ({cs_count / total:.1%}) | "
        f"Thiếu thông tin: {missing_count}"
    )


def generate_pink_noise(target_len: int) -> np.ndarray:
    """Sinh nhiễu hồng (1/f pink noise) mô phỏng tiếng quạt/môi trường tự nhiên hơn nhiễu trắng."""
    white = np.random.normal(0.0, 1.0, target_len).astype(np.float32)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(target_len)
    freqs[0] = 1.0
    pink_spectrum = spectrum / np.sqrt(freqs)
    pink_spectrum[0] = 0.0
    pink = np.fft.irfft(pink_spectrum, n=target_len).astype(np.float32)
    std = float(np.std(pink)) + 1e-8
    return pink / std


def load_noise_clip(noise_dir: str, target_len: int, sample_rate: int, ffmpeg_exe: str) -> np.ndarray:
    """Lấy 1 đoạn nhiễu nền từ noise_samples/; nếu chưa có file thật thì dùng pink noise."""
    noise_files = list(Path(noise_dir).glob("*.wav")) if os.path.isdir(noise_dir) else []
    if noise_files:
        chosen = random.choice(noise_files)
        samples = decode_audio_to_pcm16_float(chosen, sample_rate, ffmpeg_exe)
        if len(samples) < target_len:
            reps = int(np.ceil(target_len / max(1, len(samples))))
            samples = np.tile(samples, reps)
        start = random.randint(0, max(0, len(samples) - target_len))
        return samples[start : start + target_len]
    return generate_pink_noise(target_len)


def mix_with_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Trộn nhiễu vào tín hiệu sạch theo đúng tỷ số SNR (dB)."""
    signal_power = float(np.mean(clean ** 2)) + 1e-10
    noise_power = float(np.mean(noise ** 2)) + 1e-10
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    mixed = clean + noise * scale
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


async def synthesize_one(
    idx: int,
    record: Dict[str, Any],
    voice: str,
    rate: str,
    pitch: str,
    noise_level: str,
    snr_used: float | None,
    cfg: Dict[str, Any],
    ffmpeg_exe: str,
    sem: asyncio.Semaphore,
    force: bool = False,
) -> Dict[str, Any]:
    import edge_tts  # type: ignore

    sample_rate = int(cfg["tts"]["sample_rate"])
    max_retries = int(cfg["tts"].get("max_retries", 3))
    out_dir = Path(cfg["paths"]["output_audio_dir"])
    audio_id = f"asr_{idx:03d}"
    wav_path = out_dir / f"{audio_id}.wav"

    # Resume: bỏ qua file đã sinh hợp lệ trừ khi truyền --force
    if not force and wav_path.exists() and wav_path.stat().st_size > 1000:
        try:
            info = sf.info(str(wav_path))
            if info.samplerate == sample_rate and info.channels == 1 and info.frames > 0:
                duration_sec = round(info.frames / info.samplerate, 2)
                return {
                    "id": audio_id,
                    "audio_path": str(wav_path).replace("\\", "/"),
                    "source": "edge_tts",
                    "voice": voice,
                    "rate": rate,
                    "pitch": pitch,
                    "noise_level": noise_level,
                    "snr_db": snr_used,
                    "duration_sec": duration_sec,
                    "tts_text": record["tts_text"],
                    "ref_text": record["ref_text"],
                    "target_tool": record["target_tool"],
                    "tags": record.get("tags", []),
                }
        except Exception:
            pass

    samples: np.ndarray | None = None
    last_err: Exception | None = None
    tts_rate = rate
    atempo: float | None = None
    if rate.startswith("-") and rate.endswith("%"):
        try:
            pct = float(rate[:-1])
            atempo = max(0.5, min(2.0, 1.0 + pct / 100.0))
            tts_rate = "+0%"
        except ValueError:
            pass

    async with sem:
        for attempt in range(1, max_retries + 1):
            tmp_mp3 = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    tmp_mp3 = tmp.name
                # Nếu lần thử trước bị NoAudioReceived, fallback pitch/rate về chuẩn "+0Hz"/"0%"
                cur_rate = tts_rate if attempt <= 2 else "+0%"
                cur_pitch = pitch if attempt <= 2 else "+0Hz"
                communicate = edge_tts.Communicate(
                    text=record["tts_text"],
                    voice=voice,
                    rate=cur_rate,
                    pitch=cur_pitch,
                )
                await communicate.save(tmp_mp3)
                samples = await asyncio.to_thread(
                    decode_audio_to_pcm16_float, tmp_mp3, sample_rate, ffmpeg_exe, atempo
                )
                await asyncio.sleep(0.25)
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    await asyncio.sleep(2.5 * attempt)
            finally:
                if tmp_mp3 and os.path.exists(tmp_mp3):
                    try:
                        os.remove(tmp_mp3)
                    except OSError:
                        pass

    if samples is None:
        raise RuntimeError(f"Thất bại khi tổng hợp {audio_id} sau {max_retries} lần thử: {last_err}")

    if cfg["noise_augmentation"]["enabled"] and noise_level in ("light", "heavy") and snr_used is not None:
        noise = load_noise_clip(cfg["paths"]["noise_dir"], len(samples), sample_rate, ffmpeg_exe)
        samples = mix_with_snr(samples, noise, snr_used)

    sf.write(str(wav_path), samples, sample_rate, subtype="PCM_16")
    duration_sec = round(len(samples) / sample_rate, 2)
    if idx % 20 == 0 or idx == 200:
        print(f"      -> Tiến độ: {idx}/200 ({audio_id}.wav, {duration_sec}s, {noise_level})", flush=True)

    return {
        "id": audio_id,
        "audio_path": str(wav_path).replace("\\", "/"),
        "source": "edge_tts",
        "voice": voice,
        "rate": rate,
        "pitch": pitch,
        "noise_level": noise_level,
        "snr_db": snr_used,
        "duration_sec": duration_sec,
        "tts_text": record["tts_text"],
        "ref_text": record["ref_text"],
        "target_tool": record["target_tool"],
        "tags": record.get("tags", []),
    }


async def run_pipeline(config_path: str, validate_only: bool = False, force: bool = False) -> None:
    cfg = load_yaml(config_path)
    out_dir = Path(cfg["paths"]["output_audio_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = Path(cfg["paths"]["raw_commands_jsonl"])
    with open(raw_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    validate_commands(records, cfg)
    if validate_only:
        print("[VALIDATE-ONLY] Toàn bộ kiểm duyệt đã đạt chuẩn.")
        return

    ffmpeg_exe = resolve_ffmpeg_exe()
    print(f"[INFO] Sử dụng ffmpeg: {ffmpeg_exe}")

    # Phân bổ 40 nhiễu nhẹ + 20 nhiễu nặng + 140 sạch (cố định seed=42 để tái lập)
    total = len(records)
    light_n = int(cfg["noise_augmentation"]["light_noise_count"])
    heavy_n = int(cfg["noise_augmentation"]["heavy_noise_count"])
    noise_labels = ["light"] * light_n + ["heavy"] * heavy_n + ["clean"] * (total - light_n - heavy_n)
    random.shuffle(noise_labels)

    snr_values: List[float | None] = []
    for nl in noise_labels:
        if nl == "light":
            lo, hi = cfg["noise_augmentation"]["light_snr_db"]
            snr_values.append(round(random.uniform(lo, hi), 1))
        elif nl == "heavy":
            lo, hi = cfg["noise_augmentation"]["heavy_snr_db"]
            snr_values.append(round(random.uniform(lo, hi), 1))
        else:
            snr_values.append(None)

    voices = cfg["tts"]["voices"]
    rates = cfg["tts"]["rates"]
    pitches = cfg["tts"]["pitches"]
    sem = asyncio.Semaphore(int(cfg["tts"]["concurrency"]))

    print(f"[INFO] Bắt đầu sinh {total} file WAV 16kHz mono bằng Edge-TTS (concurrency={cfg['tts']['concurrency']})...")
    tasks = []
    for idx, rec in enumerate(records, start=1):
        voice = voices[idx % len(voices)]
        rate = rates[idx % len(rates)]
        pitch = pitches[idx % len(pitches)]
        tasks.append(
            synthesize_one(
                idx=idx,
                record=rec,
                voice=voice,
                rate=rate,
                pitch=pitch,
                noise_level=noise_labels[idx - 1],
                snr_used=snr_values[idx - 1],
                cfg=cfg,
                ffmpeg_exe=ffmpeg_exe,
                sem=sem,
                force=force,
            )
        )

    manifest_items = await asyncio.gather(*tasks)
    manifest_items.sort(key=lambda x: x["id"])

    manifest_path = Path(cfg["paths"]["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    noise_counts = Counter(item["noise_level"] for item in manifest_items)
    voice_counts = Counter(item["voice"] for item in manifest_items)
    print(f"[DONE] Đã xuất {len(manifest_items)} file WAV 16kHz và manifest tại: {manifest_path}")
    print(f"       Nhiễu: {dict(noise_counts)} | Giọng đọc: {dict(voice_counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh 200 file audio đánh giá ASR từ raw_commands.jsonl")
    parser.add_argument("--config", default="configs/asr_datagen.yaml", help="Đường dẫn file cấu hình YAML")
    parser.add_argument("--validate-only", action="store_true", help="Chỉ kiểm duyệt raw_commands.jsonl, không chạy TTS")
    parser.add_argument("--force", action="store_true", help="Sinh đè lại toàn bộ file WAV dù đã tồn tại")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args.config, validate_only=args.validate_only, force=args.force))


if __name__ == "__main__":
    main()
