/**
 * frontend/dist/js/voiceDock.js
 * Thanh điều khiển giọng nói trung tâm:
 * - Thu âm mic thật qua MediaRecorder (audio/webm), 4 trạng thái trực quan
 * - 4 nút "Chạy thử giọng mẫu" dùng 4 file .wav thật tại /samples/*.wav
 *   (vừa phát loa cho BGK nghe, vừa gửi chính file .wav lên POST /api/agent/voice)
 * - Tự phát TTS audio_base64 (kèm nút tắt tiếng), ô nhập text dự phòng & nút chọn nhanh CLARIFY
 */

import { sendVoiceCommand } from "./apiClient.js";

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
      }
    } catch (err) {
      this.state = "idle";
      this.render();
      this.onError(err.message || "Lỗi xử lý lệnh thoại.");
    }
  }

  async toggleMic() {
    if (this.state === "processing") return;

    if (this.state === "recording" && this.mediaRecorder) {
      try {
        if (this.mediaRecorder.state === "recording") {
          this.mediaRecorder.requestData?.();
          this.mediaRecorder.stop();
        }
      } catch {
        this.state = "idle";
        this.render();
      }
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.onError("Trình duyệt không hỗ trợ thu âm (hãy mở bằng https:// hoặc http://localhost).");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : MediaRecorder.isTypeSupported("audio/mp4")
            ? "audio/mp4"
            : "";
      this.audioChunks = [];
      this.mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

      // Thanh đo sóng âm trực tiếp để người dùng thấy ngay micro có đang thu tiếng hay không
      let audioCtx = null;
      let meterRaf = null;
      let maxPeakSeen = 0;
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (Ctx) {
          audioCtx = new Ctx();
          const source = audioCtx.createMediaStreamSource(stream);
          const analyser = audioCtx.createAnalyser();
          analyser.fftSize = 256;
          source.connect(analyser);
          const buf = new Uint8Array(analyser.frequencyBinCount);
          const updateMeter = () => {
            if (this.state !== "recording") return;
            analyser.getByteTimeDomainData(buf);
            let peak = 0;
            for (let i = 0; i < buf.length; i++) {
              const v = Math.abs((buf[i] - 128) / 128);
              if (v > peak) peak = v;
            }
            if (peak > maxPeakSeen) maxPeakSeen = peak;
            const bar = this.root.querySelector("#mic-level-fill");
            if (bar) {
              const pct = Math.min(100, Math.round(peak * 250));
              bar.style.width = `${pct}%`;
            }
            meterRaf = requestAnimationFrame(updateMeter);
          };
          meterRaf = requestAnimationFrame(updateMeter);
        }
      } catch {
        // Không chặn ghi âm nếu AudioContext bị giới hạn
      }

      this.mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this.audioChunks.push(e.data);
      };

      this.mediaRecorder.onstop = async () => {
        if (meterRaf) cancelAnimationFrame(meterRaf);
        if (audioCtx) audioCtx.close().catch(() => {});
        stream.getTracks().forEach((t) => t.stop());

        const actualType = this.mediaRecorder.mimeType || mimeType || "audio/webm";
        const ext = actualType.includes("mp4") ? "m4a" : "webm";
        const blob = new Blob(this.audioChunks, { type: actualType });
        if (blob.size < 300) {
          this.state = "idle";
          this.render();
          this.onError("Đoạn ghi âm quá ngắn hoặc trống. Bạn hãy bấm Nói, nói rõ câu lệnh rồi mới bấm Dừng nhé.");
          return;
        }
        if (maxPeakSeen > 0 && maxPeakSeen < 0.01) {
          this.onError("Tín hiệu micro rất nhỏ (gần như im lặng). Hãy kiểm tra lại thiết bị micro mặc định trong trình duyệt.");
        }
        await this._dispatchCommand(
          { audioBlob: blob, filename: `mic_recording.${ext}` },
          `Đang gửi bản ghi (${(blob.size / 1024).toFixed(1)} KB) qua Silero VAD + Whisper...`
        );
      };

      this.mediaRecorder.start(250);
      this.state = "recording";
      this.render();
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
      if (this.muted && this.currentAudio) this.currentAudio.pause();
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
          .map(([k, v]) => `${k === "size" ? "size" : "màu"} ${v}`)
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
