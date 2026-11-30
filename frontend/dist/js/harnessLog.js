/**
 * frontend/dist/js/harnessLog.js
 * Hiển thị timeline các bước Agent Harness (render nối tiếp mỗi 150ms):
 * - ASR & Normalizer kèm badge màu avg_logprob: Xanh >= -0.35, Vàng -0.50..-0.35, Đỏ < -0.50
 * - Guardrail Mức 0 / Mức 1 (CLARIFY) / Mức 2 (SECURE HANDOFF)
 * - Tool Execution & SELF_CORRECTION nổi bật + tổng độ trễ từng chặng
 */

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function getLogprobBadge(avgLogprob) {
  if (avgLogprob === undefined || avgLogprob === null) return "";
  const val = Number(avgLogprob);
  let cls = "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
  let label = "Rõ";
  if (val < -0.50) {
    cls = "bg-rose-500/20 text-rose-300 border-rose-500/40";
    label = "Nhiễu/Thấp";
  } else if (val < -0.35) {
    cls = "bg-amber-500/20 text-amber-300 border-amber-500/40";
    label = "Trung bình";
  }
  return `<span class="text-[11px] font-mono px-2 py-0.5 rounded-full border ${cls}">avg_logprob: ${val.toFixed(2)} (${label})</span>`;
}

function getStageBadge(step) {
  const stage = step.stage || "STEP";
  if (stage === "SELF_CORRECTION") {
    return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md bg-amber-500/25 text-amber-300 border border-amber-400/50">SELF_CORRECTION</span>`;
  }
  if (stage === "GUARDRAIL") {
    const lvl = step.risk_level ?? 0;
    const cls =
      lvl === 2
        ? "bg-rose-500/25 text-rose-300 border-rose-500/50"
        : lvl === 1
          ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
          : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
    return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md border ${cls}">GUARDRAIL · Mức ${lvl}</span>`;
  }
  if (stage === "ASR") {
    return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">ASR + NORMALIZER</span>`;
  }
  if (stage === "TOOL_EXEC") {
    const tool = step.tool_name ? ` · ${escapeHtml(step.tool_name)}` : "";
    return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md bg-indigo-500/20 text-indigo-300 border border-indigo-500/40">TOOL${tool}</span>`;
  }
  if (stage === "TTS") {
    return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md bg-purple-500/20 text-purple-300 border border-purple-500/40">EDGE-TTS</span>`;
  }
  return `<span class="text-[11px] font-bold px-2 py-0.5 rounded-md bg-slate-700 text-slate-200">${escapeHtml(stage)}</span>`;
}

export class HarnessLogView {
  constructor(rootEl) {
    this.root = rootEl;
    this._timers = [];
    this.renderEmpty();
  }

  _clearTimers() {
    this._timers.forEach((id) => clearTimeout(id));
    this._timers = [];
  }

  renderEmpty() {
    this._clearTimers();
    this.root.innerHTML = `
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-semibold text-white flex items-center gap-2">
          <i data-lucide="activity" class="w-4 h-4 text-indigo-400"></i>
          <span>Tiến trình suy luận Agent Harness</span>
        </h2>
        <span class="text-xs text-slate-500">Realtime Timeline</span>
      </div>
      <div class="flex-1 flex flex-col items-center justify-center text-center border border-dashed border-slate-800 rounded-xl p-6 text-slate-500">
        <i data-lucide="cpu" class="w-8 h-8 mb-2 opacity-60"></i>
        <p class="text-sm">Nhấn nút Micro hoặc chọn 1 trong 4 giọng mẫu WAV bên trái để xem mạch suy luận từng bước.</p>
      </div>
    `;
    window.lucide?.createIcons();
  }

  renderLoading(label = "Đang nhận diện giọng nói & chạy Agent Harness...") {
    this._clearTimers();
    this.root.innerHTML = `
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-semibold text-white flex items-center gap-2">
          <i data-lucide="activity" class="w-4 h-4 text-indigo-400"></i>
          <span>Tiến trình suy luận Agent Harness</span>
        </h2>
        <span class="text-xs text-cyan-400 animate-pulse">Đang xử lý...</span>
      </div>
      <div class="flex-1 flex flex-col items-center justify-center gap-3 border border-slate-800 bg-slate-950/50 rounded-xl p-6">
        <div class="w-8 h-8 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin"></div>
        <p class="text-sm text-slate-300">${escapeHtml(label)}</p>
      </div>
    `;
    window.lucide?.createIcons();
  }

  renderSteps(steps = [], totalLatencyMs = 0) {
    this._clearTimers();
    this.root.innerHTML = `
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-semibold text-white flex items-center gap-2">
          <i data-lucide="activity" class="w-4 h-4 text-indigo-400"></i>
          <span>Tiến trình suy luận Agent Harness</span>
        </h2>
        <span class="text-xs font-mono px-2.5 py-0.5 rounded-full bg-slate-800 text-cyan-300 border border-slate-700">
          Tổng: ${totalLatencyMs} ms
        </span>
      </div>
      <div id="harness-steps-list" class="flex-1 space-y-2.5 overflow-y-auto max-h-[300px] pr-1"></div>
    `;
    window.lucide?.createIcons();

    const listEl = this.root.querySelector("#harness-steps-list");
    steps.forEach((step, idx) => {
      const tid = setTimeout(() => {
        const card = document.createElement("div");
        const borderCls =
          step.stage === "SELF_CORRECTION"
            ? "border-amber-500/50 bg-amber-500/5"
            : step.status === "blocked"
              ? "border-rose-500/50 bg-rose-500/5"
              : "border-slate-800 bg-slate-950/70";
        card.className = `step-enter rounded-xl border p-3 ${borderCls}`;

        const norms =
          step.applied_normalizations && step.applied_normalizations.length
            ? `<div class="mt-1.5 flex flex-wrap gap-1">${step.applied_normalizations
                .map(
                  (n) =>
                    `<span class="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300">${escapeHtml(n)}</span>`
                )
                .join("")}</div>`
            : "";

        card.innerHTML = `
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-1.5 flex-wrap">
              <span class="text-xs font-mono text-slate-500">#${step.step || idx + 1}</span>
              ${getStageBadge(step)}
              ${step.stage === "ASR" ? getLogprobBadge(step.avg_logprob) : ""}
            </div>
            <span class="text-[11px] font-mono text-slate-400">${step.latency_ms ?? 0} ms</span>
          </div>
          <p class="text-xs text-slate-200 mt-1.5 leading-relaxed">${escapeHtml(step.detail)}</p>
          ${norms}
        `;
        listEl.appendChild(card);
        listEl.scrollTop = listEl.scrollHeight;
      }, idx * 150);
      this._timers.push(tid);
    });
  }
}
