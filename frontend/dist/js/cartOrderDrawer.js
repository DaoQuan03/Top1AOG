/**
 * frontend/dist/js/cartOrderDrawer.js
 * Ngăn kéo Giỏ hàng, Voucher & Danh sách đơn hàng (REST thuần gọi /api/v1/*).
 */

import { applyVouchers, formatVND, manageCart, manageOrders, prepareCheckout } from "./apiClient.js";

export class CartOrderDrawer {
  constructor(overlayEl, rootEl, badgeEl, { onOpenPinModal, onNotify }) {
    this.overlay = overlayEl;
    this.root = rootEl;
    this.badgeEl = badgeEl;
    this.onOpenPinModal = onOpenPinModal;
    this.onNotify = onNotify;

    this.activeTab = "cart"; // cart | orders
    this.cart = { items: [], applied_vouchers: [], subtotal: 0, discount_amount: 0, shipping_fee: 0, final_total: 0 };
    this.orders = [];

    this.overlay.onclick = () => this.close();
  }

  open(tab = "cart") {
    this.activeTab = tab;
    this.overlay.classList.remove("hidden");
    this.root.classList.remove("translate-x-full");
    this.refreshAll();
  }

  close() {
    this.overlay.classList.add("hidden");
    this.root.classList.add("translate-x-full");
  }

  async refreshCart() {
    try {
      const res = await manageCart({ action: "view" });
      this.cart = res.cart || this.cart;
      const totalQty = (this.cart.items || []).reduce((acc, it) => acc + Number(it.quantity || 0), 0);
      this.badgeEl.textContent = String(totalQty);
      this.render();
    } catch {
      /* ignore transient */
    }
  }

  async refreshOrders() {
    try {
      const res = await manageOrders({ action: "list" });
      this.orders = res.orders || [];
      this.render();
    } catch {
      /* ignore transient */
    }
  }

  async refreshAll() {
    await Promise.all([this.refreshCart(), this.refreshOrders()]);
  }

  render() {
    const cartCount = (this.cart.items || []).length;
    const orderCount = this.orders.length;

    const cartContent = !cartCount
      ? `<div class="text-center py-12 text-slate-400 text-sm">Giỏ hàng đang trống. Hãy tìm và thêm sản phẩm bằng giọng nói hoặc nút "+ Giỏ".</div>`
      : `
        <div class="space-y-3">
          ${this.cart.items
            .map(
              (it) => `
                <div class="flex gap-3 p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                  <img src="${it.thumbnail_url || ""}" class="w-16 h-16 rounded-lg object-cover border border-slate-800 shrink-0" />
                  <div class="flex-1 min-w-0">
                    <p class="text-xs font-semibold text-white line-clamp-2">${it.name}</p>
                    <p class="text-[11px] text-cyan-300 mt-0.5">${Object.entries(it.selected_variants || {})
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(" · ")}</p>
                    <div class="flex items-center justify-between mt-1.5">
                      <span class="text-xs font-bold text-amber-400">${formatVND(it.unit_price)} × ${it.quantity}</span>
                      <button type="button" data-remove-id="${it.product_id}" class="remove-item-btn text-xs text-rose-400 hover:text-rose-300">Xóa</button>
                    </div>
                  </div>
                </div>
              `
            )
            .join("")}
        </div>

        <div class="mt-4 p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-2 text-xs">
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Mã giảm giá đã áp</span>
            <button type="button" id="auto-voucher-btn" class="text-cyan-400 hover:text-cyan-300 font-semibold">Tự chọn mã tốt nhất</button>
          </div>
          <div class="flex flex-wrap gap-1.5">
            ${
              (this.cart.applied_vouchers || []).length
                ? this.cart.applied_vouchers
                    .map((c) => `<span class="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-mono">${c}</span>`)
                    .join("")
                : `<span class="text-slate-500">Chưa áp mã nào</span>`
            }
          </div>
          <div class="pt-2 border-t border-slate-800 space-y-1">
            <div class="flex justify-between"><span class="text-slate-400">Tạm tính</span><span>${formatVND(this.cart.subtotal)}</span></div>
            <div class="flex justify-between"><span class="text-slate-400">Phí vận chuyển</span><span>${formatVND(this.cart.shipping_fee)}</span></div>
            <div class="flex justify-between"><span class="text-slate-400">Giảm giá</span><span class="text-emerald-400">-${formatVND(this.cart.discount_amount)}</span></div>
            <div class="flex justify-between text-sm font-bold pt-1.5 border-t border-slate-800">
              <span>Tổng thanh toán</span><span class="text-amber-400">${formatVND(this.cart.final_total)}</span>
            </div>
          </div>
          <button type="button" id="drawer-checkout-btn" class="w-full mt-2 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-sm transition">
            Đặt hàng COD (Xác nhận PIN)
          </button>
        </div>
      `;

    const ordersContent = !orderCount
      ? `<div class="text-center py-12 text-slate-400 text-sm">Chưa có đơn hàng nào trong phiên này.</div>`
      : `
        <div class="space-y-3">
          ${this.orders
            .map((o) => {
              const isCancelled = o.status === "cancelled";
              const badgeCls = isCancelled
                ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
              return `
                <div class="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 text-xs space-y-1.5">
                  <div class="flex items-center justify-between">
                    <span class="font-mono font-bold text-cyan-300">${o.order_id}</span>
                    <span class="px-2 py-0.5 rounded-full border ${badgeCls}">${o.status}</span>
                  </div>
                  <p class="text-slate-300">${o.items.length} sản phẩm · ${o.payment_method} · ${o.shipping_method}</p>
                  <p class="text-amber-400 font-bold">${formatVND(o.final_total)}</p>
                  ${o.cancel_reason ? `<p class="text-rose-400">Lý do hủy: ${o.cancel_reason}</p>` : ""}
                  ${
                    !isCancelled
                      ? `<button type="button" data-cancel-oid="${o.order_id}" class="cancel-order-btn mt-1 text-rose-400 hover:text-rose-300 underline">Hủy đơn hàng</button>`
                      : ""
                  }
                </div>
              `;
            })
            .join("")}
        </div>
      `;

    this.root.innerHTML = `
      <div class="p-4 border-b border-slate-800 flex items-center justify-between">
        <div class="flex gap-2">
          <button type="button" id="tab-cart-btn" class="text-xs px-3 py-1.5 rounded-lg font-semibold ${
            this.activeTab === "cart" ? "bg-cyan-500 text-slate-950" : "bg-slate-800 text-slate-300"
          }">Giỏ hàng (${cartCount})</button>
          <button type="button" id="tab-orders-btn" class="text-xs px-3 py-1.5 rounded-lg font-semibold ${
            this.activeTab === "orders" ? "bg-cyan-500 text-slate-950" : "bg-slate-800 text-slate-300"
          }">Đơn hàng (${orderCount})</button>
        </div>
        <button type="button" id="drawer-close-btn" class="text-slate-400 hover:text-white p-1">
          <i data-lucide="x" class="w-5 h-5"></i>
        </button>
      </div>
      <div class="flex-1 overflow-y-auto p-4">
        ${this.activeTab === "cart" ? cartContent : ordersContent}
      </div>
    `;
    window.lucide?.createIcons();

    this.root.querySelector("#drawer-close-btn").onclick = () => this.close();
    this.root.querySelector("#tab-cart-btn").onclick = () => {
      this.activeTab = "cart";
      this.render();
    };
    this.root.querySelector("#tab-orders-btn").onclick = () => {
      this.activeTab = "orders";
      this.render();
    };

    this.root.querySelectorAll(".remove-item-btn").forEach((btn) => {
      btn.onclick = async () => {
        await manageCart({ action: "remove", product_id: btn.dataset.removeId });
        this.onNotify("Đã xóa sản phẩm khỏi giỏ hàng.");
        this.refreshCart();
      };
    });

    const autoVoucherBtn = this.root.querySelector("#auto-voucher-btn");
    if (autoVoucherBtn) {
      autoVoucherBtn.onclick = async () => {
        const res = await applyVouchers(true);
        this.onNotify(res.message);
        this.refreshCart();
      };
    }

    const checkoutBtn = this.root.querySelector("#drawer-checkout-btn");
    if (checkoutBtn) {
      checkoutBtn.onclick = async () => {
        const res = await prepareCheckout("COD", "Nhà riêng", "Nhanh");
        if (res.status === "ready_for_confirm") {
          this.close();
          this.onOpenPinModal(res);
        } else {
          this.onNotify(res.message, "error");
        }
      };
    }

    this.root.querySelectorAll(".cancel-order-btn").forEach((btn) => {
      btn.onclick = async () => {
        const oid = btn.dataset.cancelOid;
        const res = await manageOrders({ action: "cancel", order_id: oid, cancel_reason: "Khách hủy trên giao diện" });
        this.onNotify(res.message);
        this.refreshOrders();
      };
    });
  }
}
