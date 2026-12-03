/**
 * frontend/dist/js/voiceDock.js
 * Thanh điều khiển giọng nói trung tâm:
 * - Thu âm mic thật qua MediaRecorder (audio/webm), 4 trạng thái trực quan
 * - 4 nút "Chạy thử giọng mẫu" dùng 4 file .wav thật tại /samples/*.wav
 *   (vừa phát loa cho BGK nghe, vừa gửi chính file .wav lên POST /api/agent/voice)
 * - Tự phát TTS audio_base64 (kèm nút tắt tiếng), ô nhập text dự phòng & nút chọn nhanh CLARIFY
 */

import { sendVoiceCommand } from "./apiClient.js";

function downsampleTo16kFallback(float32Samples, inputSampleRate, targetRate = 16000) {
  if (!float32Samples.length) return new Float32Array(0);
  if (inputSampleRate === targetRate) return float32Samples;
  const ratio = inputSampleRate / targetRate;
  const newLen = Math.max(1, Math.round(float32Samples.length / ratio));
  const out = new Float32Array(newLen);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < newLen) {
    const nextOffsetBuffer = Math.min(float32Samples.length, Math.round((offsetResult + 1) * ratio));
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += float32Samples[i];
      count++;
    }
    out[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return out;
}

async function conditionAndResampleTo16k(float32Samples, inputSampleRate, targetRate = 16000) {
  if (!float32Samples.length) return new Float32Array(0);
  // Cắt bỏ nhẹ 40ms cuối (tiếng click chuột lúc bấm nút Dừng) nếu bản ghi đủ dài (> 0.6s)
  let trimmed = float32Samples;
  const tailCut = Math.floor(inputSampleRate * 0.04);
  if (trimmed.length > inputSampleRate * 0.6 && tailCut > 0) {
    trimmed = trimmed.subarray(0, trimmed.length - tailCut);
  }

  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!OfflineCtx) {
    return downsampleTo16kFallback(trimmed, inputSampleRate, targetRate);
  }
  try {
    const durationSec = trimmed.length / inputSampleRate;
    const targetLen = Math.max(1, Math.ceil(durationSec * targetRate));
    const offline = new OfflineCtx(1, targetLen, targetRate);
    const srcBuf = offline.createBuffer(1, trimmed.length, inputSampleRate);
    srcBuf.copyToChannel(trimmed, 0);

    const src = offline.createBufferSource();
    src.buffer = srcBuf;

    // Lọc thông cao 85 Hz bằng BiquadFilter gốc của trình duyệt: loại bỏ ù quạt laptop / DC offset,
    // đồng thời dùng bộ resample sinc chống răng cưa (anti-aliasing) để giữ trọn phụ âm tiếng Việt.
    const hp = offline.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 85;
    hp.Q.value = 0.707;

    src.connect(hp);
    hp.connect(offline.destination);
    src.start(0);

    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  } catch {
    return downsampleTo16kFallback(trimmed, inputSampleRate, targetRate);
  }
}

function encodeWav16kMono(samples, sampleRate = 16000) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

const SAMPLE_DEMOS = [
  {
    id: "01",
    file: "/samples/01_search_slang.wav",
    title: "1. Tìm kiếm tiếng lóng",
    subtitle: "Tai nghe Sony dưới 2 củ rưỡi, chính hãng",
    badge: "SLANG",
    color: "cyan",
  },
  {
    id: "02",
    file: "/samples/02_typo_brand.wav",
    title: "2. Tự sửa lỗi hãng ASR",
    subtitle: "Đọc lơ lớ 'giày nai' → tự sửa Nike",
    badge: "SELF-FIX",
    color: "amber",
  },
  {
    id: "03",
    file: "/samples/03_missing_size.wav",
    title: "3. Thiếu size/màu (CLARIFY)",
    subtitle: "Thêm giày Nike số 1 thiếu biến thể",
    badge: "CLARIFY",
    color: "indigo",
  },
  {
    id: "04",
    file: "/samples/04_checkout_pin.wav",
    title: "4. Áp mã & Chốt đơn PIN",
    subtitle: "Thanh toán COD → bật Secure Handoff PIN",
    badge: "PIN",
    color: "rose",
  },
];

export class VoiceDockView {
  constructor(rootEl, { onStartProcessing, onTurnResult, onError }) {
    this.root = rootEl;
    this.onStartProcessing = onStartProcessing;
    this.onTurnResult = onTurnResult;
    this.onError = onError;

    this.state = "idle"; // idle | recording | processing | speaking
    this.muted = false;
    this.showTextFallback = false;
    this.mediaRecorder = null;
    this.audioChunks = [];
    this._stopRecorder = null;
    this.lastRecordedUrl = null;
    this.currentAudio = null;
    this.lastReply = "";
    this.clarifyData = null;
    this.selectedClarify = {};

    this.render();
  }

  _statusMeta() {
    switch (this.state) {
      case "recording":
        return { text: "Đang nghe... (nhấn lại để dừng)", cls: "bg-rose-500/20 text-rose-300 border-rose-500/40" };
      case "processing":
        return { text: "Agent đang xử lý...", cls: "bg-amber-500/20 text-amber-300 border-amber-500/40" };
      case "speaking":
        return { text: "Đang đọc phản hồi TTS...", cls: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40" };
      default:
        return { text: "Sẵn sàng nhận lệnh", cls: "bg-slate-800 text-slate-300 border-slate-700" };
    }
  }

  setClarify(uiPayload) {
    if (uiPayload && uiPayload.type === "clarify") {
      this.clarifyData = uiPayload;
      this.selectedClarify = {};
    } else {
      this.clarifyData = null;
      this.selectedClarify = {};
    }
    this.render();
  }

  async playTtsBase64(b64) {
    if (!b64 || this.muted) return;
    try {
      if (this.currentAudio) {
        this.currentAudio.pause();
      }
      this.state = "speaking";
      this.render();
      const audio = new Audio(`data:audio/mpeg;base64,${b64}`);
      this.currentAudio = audio;
      audio.onended = () => {
        if (this.state === "speaking") {
          this.state = "idle";
          this.render();
        }
      };
      audio.onerror = () => {
        this.state = "idle";
        this.render();
      };
      await audio.play();
    } catch {
      this.state = "idle";
      this.render();
    }
  }

  speakBrowserTts(text) {
    if (!text || this.muted || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = "vi-VN";
      utter.rate = 1.05;
      const voices = window.speechSynthesis.getVoices() || [];
      const viVoice = voices.find((v) => (v.lang || "").toLowerCase().startsWith("vi"));
      // Chỉ phát Web Speech fallback khi thiết bị có sẵn gói giọng tiếng Việt thật (tránh giọng tiếng Anh đọc chữ Việt)
      if (!viVoice) return;
      utter.voice = viVoice;
      this.state = "speaking";
      this.render();
      utter.onend = () => {
        if (this.state === "speaking") {
          this.state = "idle";
          this.render();
        }
      };
      utter.onerror = () => {
        if (this.state === "speaking") {
          this.state = "idle";
          this.render();
        }
      };
      window.speechSynthesis.speak(utter);
    } catch {
      this.state = "idle";
      this.render();
    }
  }

  async _dispatchCommand(payload, loadingLabel) {
    this.state = "processing";
    this.render();
    this.onStartProcessing(loadingLabel);
    try {
      const data = await sendVoiceCommand(payload);
      this.lastReply = data.reply_text || "";
      this.state = "idle";
      this.setClarify(data.ui_payload);
      this.onTurnResult(data);
      if (data.audio_base64) {
        this.playTtsBase64(data.audio_base64);
      } else if (data.reply_text) {
        this.speakBrowserTts(data.reply_text);
      }
    } catch (err) {
      this.state = "idle";
      this.render();
      this.onError(err.message || "Lỗi xử lý lệnh thoại.");
    }
  }

  async toggleMic() {
    if (this.state === "processing") return;
    try {
      if (this.currentAudio) this.currentAudio.pause();
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    } catch {}

    if (this.state === "recording" && this._stopRecorder) {
      const stopFn = this._stopRecorder;
      this._stopRecorder = null;
      await stopFn();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.onError("Trình duyệt không hỗ trợ thu âm (hãy mở bằng https:// hoặc http://localhost).");
      return;
    }

    try {
      // Tắt toàn bộ DSP WebRTC (echoCancellation, noiseSuppression, autoGainControl) để thu raw PCM sạch,
      // tránh nén méo 2 lần hoặc vỡ đỉnh sóng (clipping) phá thanh điệu tiếng Việt
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });

      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) {
        // Thu PCM 16kHz mono .wav không nén trực tiếp trong trình duyệt (không mất chất lượng do Opus/WebM)
        const audioCtx = new Ctx();
        if (audioCtx.state === "suspended") {
          await audioCtx.resume();
        }
        const source = audioCtx.createMediaStreamSource(stream);
        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        const silentGain = audioCtx.createGain();
        silentGain.gain.value = 0;

        const pcmChunks = [];
        let totalSamples = 0;
        let maxPeakSeen = 0;

        processor.onaudioprocess = (e) => {
          if (this.state !== "recording") return;
          const input = e.inputBuffer.getChannelData(0);
          const copy = new Float32Array(input.length);
          let peak = 0;
          for (let i = 0; i < input.length; i++) {
            const v = input[i];
            copy[i] = v;
            const av = Math.abs(v);
            if (av > peak) peak = av;
          }
          if (peak > maxPeakSeen) maxPeakSeen = peak;
          pcmChunks.push(copy);
          totalSamples += copy.length;

          const bar = this.root.querySelector("#mic-level-fill");
          if (bar) {
            bar.style.width = `${Math.min(100, Math.round(peak * 250))}%`;
          }
        };

        source.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(audioCtx.destination);

        this.state = "recording";
        this.render();

        this._stopRecorder = async () => {
          try {
            processor.disconnect();
            source.disconnect();
            silentGain.disconnect();
          } catch {}
          stream.getTracks().forEach((t) => t.stop());
          const sampleRate = audioCtx.sampleRate || 48000;
          await audioCtx.close().catch(() => {});

          if (totalSamples < sampleRate * 0.25) {
            this.state = "idle";
            this.render();
            this.onError("Đoạn ghi âm quá ngắn. Bạn hãy bấm Nói, nói rõ câu lệnh rồi mới bấm Dừng nhé.");
            return;
          }

          const merged = new Float32Array(totalSamples);
          let offset = 0;
          for (const chunk of pcmChunks) {
            merged.set(chunk, offset);
            offset += chunk.length;
          }
          const resampled = await conditionAndResampleTo16k(merged, sampleRate, 16000);
          const wavBlob = encodeWav16kMono(resampled, 16000);
          if (this.lastRecordedUrl) URL.revokeObjectURL(this.lastRecordedUrl);
          this.lastRecordedUrl = URL.createObjectURL(wavBlob);

          if (maxPeakSeen < 0.01) {
            this.onError("Tín hiệu micro rất nhỏ (gần như im lặng). Hãy kiểm tra thiết bị micro mặc định trong trình duyệt.");
          }
          await this._dispatchCommand(
            { audioBlob: wavBlob, filename: "mic_recording.wav" },
            `Đang gửi âm thanh WAV 16kHz sạch (${(wavBlob.size / 1024).toFixed(1)} KB) qua ASR...`
          );
        };
        return;
      }

      // Fallback nếu trình duyệt không hỗ trợ AudioContext
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
      this.audioChunks = [];
      this.mediaRecorder = mimeType
        ? new MediaRecorder(stream, { mimeType, audioBitsPerSecond: 128000 })
        : new MediaRecorder(stream);

      this.mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this.audioChunks.push(e.data);
      };

      this.mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(this.audioChunks, { type: this.mediaRecorder.mimeType || "audio/webm" });
        if (blob.size < 300) {
          this.state = "idle";
          this.render();
          this.onError("Đoạn ghi âm quá ngắn hoặc trống.");
          return;
        }
        await this._dispatchCommand(
          { audioBlob: blob, filename: "mic_recording.webm" },
          `Đang gửi bản ghi (${(blob.size / 1024).toFixed(1)} KB) qua Whisper GPU...`
        );
      };

      this.mediaRecorder.start(250);
      this.state = "recording";
      this.render();
      this._stopRecorder = async () => {
        if (this.mediaRecorder && this.mediaRecorder.state === "recording") {
          this.mediaRecorder.requestData?.();
          this.mediaRecorder.stop();
        }
      };
    } catch (err) {
      this.state = "idle";
      this.render();
      this.onError("Không thể mở micro: " + (err.message || "Chưa cấp quyền micro."));
    }
  }

  async runSampleWav(sample) {
    if (this.state === "processing" || this.state === "recording") return;
    try {
      const resp = await fetch(sample.file);
      if (!resp.ok) throw new Error(`Không tải được file mẫu ${sample.file}`);
      const blob = await resp.blob();

      // Phát loa file WAV mẫu song song để ban giám khảo nghe trực tiếp giọng đầu vào
      if (!this.muted) {
        const previewAudio = new Audio(sample.file);
        previewAudio.play().catch(() => {});
      }

      const filename = sample.file.split("/").pop();
      await this._dispatchCommand(
        { audioBlob: blob, filename },
        `Đang chạy giọng mẫu '${sample.title}' xuyên tuyến ASR → Normalizer → Harness...`
      );
    } catch (err) {
      this.onError(err.message);
    }
  }

  render() {
    const meta = this._statusMeta();
    const isRec = this.state === "recording";
    const isBusy = this.state === "processing";

    const clarifyHtml = this.clarifyData
      ? `
        <div class="mt-3 p-3 rounded-xl bg-indigo-500/10 border border-indigo-500/40 space-y-2.5">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold text-indigo-300">Chọn nhanh phân loại còn thiếu (${this.clarifyData.product_name}):</span>
          </div>
          ${Object.entries(this.clarifyData.available_variants || {})
            .map(([k, opts]) => {
              const label = { color: "Màu sắc", size: "Size", storage: "Dung lượng", switch: "Switch" }[k] || k;
              return `
                <div class="flex items-center gap-1.5 flex-wrap">
                  <span class="text-[11px] text-slate-400 mr-1">${label}:</span>
                  ${opts
                    .map((opt) => {
                      const active = this.selectedClarify[k] === opt;
                      const cls = active
                        ? "bg-cyan-500 text-slate-950 font-bold border-cyan-400"
                        : "bg-slate-800 text-slate-200 border-slate-700 hover:border-cyan-500/60";
                      return `<button type="button" data-clarify-key="${k}" data-clarify-val="${opt}" class="clarify-chip text-xs px-2.5 py-1 rounded-lg border transition ${cls}">${opt}</button>`;
                    })
                    .join("")}
                </div>
              `;
            })
            .join("")}
          <button type="button" id="submit-clarify-btn" class="w-full py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold transition">
            Xác nhận thêm vào giỏ
          </button>
        </div>
      `
      : "";

    this.root.innerHTML = `
      <div class="space-y-4">
        <div class="flex items-center justify-between gap-2">
          <h2 class="text-sm font-semibold text-white flex items-center gap-2">
            <i data-lucide="mic" class="w-4 h-4 text-cyan-400"></i>
            <span>Điều khiển bằng Giọng nói</span>
          </h2>
          <div class="flex items-center gap-2">
            <span class="text-[11px] px-2.5 py-0.5 rounded-full border ${meta.cls}">${meta.text}</span>
            <button id="toggle-mute-btn" title="${this.muted ? "Bật loa TTS" : "Tắt loa TTS"}" class="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300">
              <i data-lucide="${this.muted ? "volume-x" : "volume-2"}" class="w-4 h-4"></i>
            </button>
            <button id="toggle-text-btn" title="Bật/tắt ô nhập text dự phòng" class="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300">
              <i data-lucide="keyboard" class="w-4 h-4"></i>
            </button>
          </div>
        </div>

        <!-- Primary Mic Button + Agent Reply -->
        <div class="flex flex-col sm:flex-row items-center gap-4 bg-slate-950/70 border border-slate-800 rounded-xl p-4">
          <button
            id="mic-btn"
            ${isBusy ? "disabled" : ""}
            class="shrink-0 w-20 h-20 rounded-full flex flex-col items-center justify-center gap-1 font-semibold text-xs transition shadow-lg ${
              isRec
                ? "bg-rose-600 hover:bg-rose-500 text-white mic-recording"
                : isBusy
                  ? "bg-slate-700 text-slate-400 cursor-not-allowed"
                  : "bg-gradient-to-br from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-white"
            }"
          >
            <i data-lucide="${isRec ? "square" : "mic"}" class="w-7 h-7"></i>
            <span>${isRec ? "Dừng" : isBusy ? "Đợi..." : "Nói"}</span>
          </button>

          <div class="flex-1 w-full">
            <p class="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-1">Phản hồi của Trợ lý AI</p>
            ${
              isRec
                ? `<div class="mb-2 flex items-center gap-2">
                     <span class="text-[11px] text-rose-300 font-medium shrink-0">Âm lượng mic:</span>
                     <div class="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden">
                       <div id="mic-level-fill" class="h-full bg-gradient-to-r from-emerald-400 to-rose-500 transition-all duration-75" style="width: 4%"></div>
                     </div>
                   </div>`
                : ""
            }
            <p class="text-sm text-slate-100 leading-relaxed min-h-[42px]">
              ${
                this.lastReply ||
                'Xin chào! Bấm nút <strong class="text-cyan-300">Nói</strong> để ra lệnh bằng micro, hoặc bấm nhanh <strong class="text-amber-300">4 nút giọng mẫu WAV</strong> bên dưới để trải nghiệm trọn luồng Agent Harness.'
              }
            </p>
            ${
              this.lastRecordedUrl && !isRec
                ? `<div class="mt-2 flex items-center gap-2">
                     <span class="text-[11px] text-slate-400 shrink-0">Nghe lại bản thu mic:</span>
                     <audio controls src="${this.lastRecordedUrl}" class="h-7 w-full max-w-[260px] opacity-90"></audio>
                   </div>`
                : ""
            }
            ${clarifyHtml}
          </div>
        </div>

        <!-- Collapsible Text Fallback -->
        <form id="text-fallback-form" class="${this.showTextFallback ? "flex" : "hidden"} gap-2">
          <input
            id="text-command-input"
            type="text"
            placeholder="Nhập lệnh dự phòng (vd: tìm tai nghe Sony dưới 2 củ rưỡi)..."
            class="flex-1 px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-700 focus:border-cyan-400 focus:outline-none text-sm text-white"
          />
          <button type="submit" ${isBusy ? "disabled" : ""} class="px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm">
            Gửi
          </button>
        </form>

        <!-- 4 Real WAV Demo Sample Buttons -->
        <div>
          <p class="text-xs font-semibold text-slate-400 mb-2 flex items-center gap-1.5">
            <i data-lucide="play-circle" class="w-3.5 h-3.5 text-amber-400"></i>
            <span>Chạy thử giọng mẫu (.wav thật — không cần micro):</span>
          </p>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
            ${SAMPLE_DEMOS.map(
              (s) => `
                <button
                  type="button"
                  data-sample-id="${s.id}"
                  ${isBusy || isRec ? "disabled" : ""}
                  class="sample-btn text-left p-2.5 rounded-xl bg-slate-950/80 hover:bg-slate-800 border border-slate-800 hover:border-cyan-500/50 transition disabled:opacity-50"
                >
                  <div class="flex items-center justify-between gap-2">
                    <span class="text-xs font-semibold text-white">${s.title}</span>
                    <span class="text-[10px] font-mono px-1.5 py-0.5 rounded bg-${s.color}-500/20 text-${s.color}-300 border border-${s.color}-500/30">${s.badge}</span>
                  </div>
                  <p class="text-[11px] text-slate-400 mt-0.5 truncate">${s.subtitle}</p>
                </button>
              `
            ).join("")}
          </div>
        </div>
      </div>
    `;
    window.lucide?.createIcons();

    this.root.querySelector("#mic-btn").onclick = () => this.toggleMic();
    this.root.querySelector("#toggle-mute-btn").onclick = () => {
      this.muted = !this.muted;
      if (this.muted) {
        if (this.currentAudio) this.currentAudio.pause();
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      }
      this.render();
    };
    this.root.querySelector("#toggle-text-btn").onclick = () => {
      this.showTextFallback = !this.showTextFallback;
      this.render();
      if (this.showTextFallback) {
        this.root.querySelector("#text-command-input")?.focus();
      }
    };

    const form = this.root.querySelector("#text-fallback-form");
    form.onsubmit = async (e) => {
      e.preventDefault();
      const input = this.root.querySelector("#text-command-input");
      const val = input.value.trim();
      if (!val) return;
      input.value = "";
      await this._dispatchCommand({ text: val }, "Đang chuẩn hóa & chạy Agent Harness...");
    };

    this.root.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.onclick = () => {
        const sample = SAMPLE_DEMOS.find((s) => s.id === btn.dataset.sampleId);
        if (sample) this.runSampleWav(sample);
      };
    });

    this.root.querySelectorAll(".clarify-chip").forEach((chip) => {
      chip.onclick = () => {
        this.selectedClarify[chip.dataset.clarifyKey] = chip.dataset.clarifyVal;
        this.render();
      };
    });

    const submitClarifyBtn = this.root.querySelector("#submit-clarify-btn");
    if (submitClarifyBtn) {
      submitClarifyBtn.onclick = async () => {
        const chosen = Object.entries(this.selectedClarify)
          .map(([k, v]) => (k === "size" ? `size ${v}` : k === "color" ? `màu ${v}` : v))
          .join(" ");
        if (!chosen) {
          this.onError("Hãy chọn ít nhất một phân loại trước khi xác nhận.");
          return;
        }
        await this._dispatchCommand({ text: `lấy ${chosen}` }, "Đang bổ sung phân loại & thêm vào giỏ...");
      };
    }
  }
}
