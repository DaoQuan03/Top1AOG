/**
 * frontend/dist/js/pinConfirmModal.js
 * Secure Handoff Modal: gọi trực tiếp POST /api/v1/orders/checkout/confirm-pin (KHÔNG đi qua LLM).
 */

import { confirmPin, formatVND } from "./apiClient.js";

export class PinConfirmModal {
  constructor(rootEl, { onOrderConfirmed }) {
    this.root = rootEl;
    this.onOrderConfirmed = onOrderConfirmed;
    this.checkoutData = null;
  }

  open(checkoutData) {
    this.checkoutData = checkoutData;
    this.render();
    this.root.classList.remove("hidden");
    this.root.classList.add("flex");
    setTimeout(() => this.root.querySelector("#pin-code-input")?.focus(), 50);
  }

  close() {
    this.root.classList.add("hidden");
    this.root.classList.remove("flex");
    this.checkoutData = null;
  }

  render() {
    const d = this.checkoutData;
    if (!d) return;

    this.root.innerHTML = `
      <div class="bg-slate-900 border border-rose-500/40 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-4">
        <div class="flex items-start justify-between gap-3">
          <div class="flex items-center gap-2.5">
            <div class="w-10 h-10 rounded-xl bg-rose-500/20 border border-rose-500/40 flex items-center justify-center">
              <i data-lucide="shield-check" class="w-5 h-5 text-rose-400"></i>
            </div>
            <div>
              <h3 class="font-bold text-white text-base">Xác nhận mã PIN thanh toán</h3>
              <span class="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 mt-0.5">
                Xác thực trực tiếp Store Backend — Không đi qua LLM
              </span>
            </div>
          </div>
          <button id="pin-close-btn" class="text-slate-400 hover:text-white p-1">
            <i data-lucide="x" class="w-5 h-5"></i>
          </button>
        </div>

        <div class="bg-slate-950/80 border border-slate-800 rounded-xl p-3.5 text-xs space-y-1.5">
          <div class="flex justify-between">
            <span class="text-slate-400">Mã phiên thanh toán</span>
            <span class="font-mono text-cyan-300">${d.checkout_session_id}</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Phương thức</span>
            <span class="font-semibold text-white">${d.payment_method} · ${d.shipping_method}</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Địa chỉ</span>
            <span class="text-slate-200 text-right max-w-[220px]">${d.shipping_address || "Mặc định"}</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Tạm tính + Ship</span>
            <span class="text-slate-200">${formatVND(d.subtotal)} + ${formatVND(d.shipping_fee)}</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Giảm giá voucher</span>
            <span class="text-emerald-400">-${formatVND(d.discount_amount)}</span>
          </div>
          <div class="flex justify-between pt-2 border-t border-slate-800 text-sm font-bold">
            <span class="text-white">Tổng thanh toán</span>
            <span class="text-amber-400">${formatVND(d.final_total)}</span>
          </div>
        </div>

        <form id="pin-form" class="space-y-3">
          <div>
            <label class="block text-xs text-slate-300 mb-1.5">Nhập mã PIN 6 chữ số <span class="text-slate-500">(mã test: <code class="text-cyan-300">123456</code>)</span></label>
            <input
              id="pin-code-input"
              type="password"
              inputmode="numeric"
              maxlength="6"
              placeholder="••••••"
              required
              class="w-full text-center tracking-[0.5em] text-xl font-mono px-4 py-3 rounded-xl bg-slate-950 border border-slate-700 focus:border-cyan-400 focus:outline-none text-white"
            />
          </div>
          <p id="pin-error-msg" class="text-xs text-rose-400 hidden"></p>
          <div class="flex gap-2">
            <button type="button" id="pin-cancel-btn" class="flex-1 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm font-medium text-slate-200">Hủy</button>
            <button type="submit" id="pin-submit-btn" class="flex-1 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-sm font-bold transition">
              Xác nhận đặt hàng
            </button>
          </div>
        </form>
      </div>
    `;
    window.lucide?.createIcons();

    this.root.querySelector("#pin-close-btn").onclick = () => this.close();
    this.root.querySelector("#pin-cancel-btn").onclick = () => this.close();
    this.root.querySelector("#pin-form").onsubmit = async (e) => {
      e.preventDefault();
      const input = this.root.querySelector("#pin-code-input");
      const errEl = this.root.querySelector("#pin-error-msg");
      const submitBtn = this.root.querySelector("#pin-submit-btn");
      const pin = input.value.trim();

      if (pin.length < 4) {
        errEl.textContent = "Mã PIN phải gồm 4 đến 6 chữ số.";
        errEl.classList.remove("hidden");
        return;
      }

      errEl.classList.add("hidden");
      submitBtn.disabled = true;
      submitBtn.textContent = "Đang xác thực...";

      try {
        const res = await confirmPin(d.checkout_session_id, pin);
        if (res.status === "confirmed") {
          this.close();
          this.onOrderConfirmed(res);
        } else {
          errEl.textContent = res.message || "Mã PIN không chính xác.";
          errEl.classList.remove("hidden");
          input.select();
        }
      } catch (err) {
        errEl.textContent = err.message || "Lỗi kết nối Store Backend.";
        errEl.classList.remove("hidden");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Xác nhận đặt hàng";
      }
    };
  }
}
