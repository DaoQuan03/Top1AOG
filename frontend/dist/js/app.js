/**
 * frontend/dist/js/app.js
 * Điểm khởi chạy chính điều phối VoiceDock, HarnessLog, ProductGrid, CartOrderDrawer và PinConfirmModal.
 */

import { manageCart, searchProducts } from "./apiClient.js";
import { CartOrderDrawer } from "./cartOrderDrawer.js";
import { HarnessLogView } from "./harnessLog.js";
import { PinConfirmModal } from "./pinConfirmModal.js";
import { ProductGridView } from "./productGrid.js";
import { VoiceDockView } from "./voiceDock.js";

function showToast(message, type = "info") {
  const root = document.getElementById("toast-root");
  const el = document.createElement("div");
  const cls =
    type === "error"
      ? "bg-rose-600 text-white border-rose-400"
      : type === "success"
        ? "bg-emerald-600 text-white border-emerald-400"
        : "bg-slate-800 text-slate-100 border-slate-600";
  el.className = `pointer-events-auto px-4 py-2.5 rounded-xl border text-xs font-medium shadow-xl ${cls}`;
  el.textContent = message;
  root.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

const latencyPill = document.getElementById("header-latency-pill");
const harnessLog = new HarnessLogView(document.getElementById("harness-log-root"));

const pinModal = new PinConfirmModal(document.getElementById("pin-modal-root"), {
  onOrderConfirmed: (res) => {
    showToast(res.message || "Chốt đơn thành công!", "success");
    cartDrawer.refreshAll();
    cartDrawer.open("orders");
  },
});

const cartDrawer = new CartOrderDrawer(
  document.getElementById("cart-drawer-overlay"),
  document.getElementById("cart-drawer-root"),
  document.getElementById("cart-badge-count"),
  {
    onOpenPinModal: (checkoutData) => pinModal.open(checkoutData),
    onNotify: (msg, type = "info") => showToast(msg, type),
  }
);

const productGrid = new ProductGridView(
  document.getElementById("product-grid-root"),
  document.getElementById("category-filters"),
  document.getElementById("product-count-badge"),
  document.getElementById("suggested-brands-bar"),
  document.getElementById("product-detail-modal"),
  {
    onCategoryChange: async (cat) => {
      const payload = cat === "Tất cả" ? { sort_by: "bestseller", limit: 8 } : { category: cat, limit: 8 };
      const res = await searchProducts(payload);
      productGrid.renderProducts(res.items, res.suggested_brands);
    },
    onQuickAdd: async (prod) => {
      // Chọn mặc định phân loại đầu tiên khi người dùng bấm nút "+ Giỏ" trực tiếp
      const defaultVars = {};
      Object.entries(prod.variants || {}).forEach(([k, vals]) => {
        if (vals && vals.length) defaultVars[k] = vals[0];
      });
      const res = await manageCart({
        action: "add",
        product_id: prod.product_id,
        quantity: 1,
        variants: defaultVars,
      });
      showToast(res.message, res.status === "ok" ? "success" : "error");
      cartDrawer.refreshCart();
    },
    onSelectSuggestedBrand: async (brand) => {
      const res = await searchProducts({ brand, limit: 8 });
      productGrid.renderProducts(res.items, res.suggested_brands);
    },
  }
);

const voiceDock = new VoiceDockView(document.getElementById("voice-dock-root"), {
  onStartProcessing: (label) => {
    harnessLog.renderLoading(label);
  },
  onTurnResult: (data) => {
    harnessLog.renderSteps(data.harness_logs || [], data.total_latency_ms || 0);
    if (latencyPill) {
      latencyPill.innerHTML = `<i data-lucide="zap" class="w-3.5 h-3.5 text-amber-400"></i><span>Phản hồi: ${data.total_latency_ms || 0} ms</span>`;
      window.lucide?.createIcons();
    }

    const ui = data.ui_payload || {};
    if (ui.type === "products") {
      productGrid.renderProducts(ui.products || [], ui.suggested_brands || []);
    }
    if (data.refresh_cart) cartDrawer.refreshCart();
    if (data.refresh_orders) cartDrawer.refreshOrders();
    if (data.require_pin && data.checkout_data) {
      pinModal.open(data.checkout_data);
    }
  },
  onError: (msg) => {
    showToast(msg, "error");
    harnessLog.renderEmpty();
  },
});

document.getElementById("open-cart-btn").onclick = () => cartDrawer.open("cart");

// Initial bootstrap: load top 8 bestseller products + cart count
(async function init() {
  try {
    const res = await searchProducts({ sort_by: "bestseller", limit: 8 });
    productGrid.renderProducts(res.items, res.suggested_brands);
    await cartDrawer.refreshAll();
  } catch (err) {
    showToast("Không tải được danh sách sản phẩm: " + err.message, "error");
  }
})();
