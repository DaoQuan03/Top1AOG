/**
 * frontend/dist/js/apiClient.js
 * Gọi toàn bộ API bằng đường dẫn tương đối (/api/v1/* & /api/agent/voice) — không hardcode domain/port.
 */

const SESSION_KEY = "vsa_session_id";

export function getSessionId() {
  let sid = sessionStorage.getItem(SESSION_KEY);
  if (!sid) {
    sid = "sess_" + Math.random().toString(36).slice(2, 10);
    sessionStorage.setItem(SESSION_KEY, sid);
  }
  return sid;
}

async function postJson(url, body, includeSession = true) {
  const headers = { "Content-Type": "application/json" };
  if (includeSession) {
    headers["X-Session-Id"] = getSessionId();
  }
  const resp = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

// 1. Search Products
export function searchProducts(payload) {
  return postJson("/api/v1/products/search", payload, false);
}

// 2. Get Product Info & Reviews
export function getProductInfo(productId, reviewFilter = "all") {
  return postJson(
    "/api/v1/products/info",
    { product_id: productId, include_reviews: true, review_filter: reviewFilter },
    false
  );
}

// 3. Manage Cart (view / add / update / remove)
export function manageCart(payload) {
  return postJson("/api/v1/cart/manage", payload, true);
}

// 4. Apply Vouchers
export function applyVouchers(autoBest = true, voucherCode = null) {
  return postJson(
    "/api/v1/cart/vouchers",
    { auto_best: autoBest, voucher_code: voucherCode },
    true
  );
}

// 5. Prepare Checkout
export function prepareCheckout(paymentMethod = "COD", addressLabel = "Nhà riêng", shippingMethod = "Nhanh") {
  return postJson(
    "/api/v1/orders/checkout/prepare",
    {
      payment_method: paymentMethod,
      address_label: addressLabel,
      shipping_method: shippingMethod,
    },
    true
  );
}

// 6. Manage Orders (list / status / cancel)
export function manageOrders(payload) {
  return postJson("/api/v1/orders/manage", payload, true);
}

// 7. Secure Handoff Confirm PIN (trực tiếp tới store_backend, KHÔNG đi qua LLM)
export function confirmPin(checkoutSessionId, pinCode) {
  return postJson(
    "/api/v1/orders/checkout/confirm-pin",
    {
      session_id: getSessionId(),
      checkout_session_id: checkoutSessionId,
      pin_code: pinCode,
    },
    false
  );
}

// 8. Unified Voice Agent REST Endpoint (multipart/form-data)
export async function sendVoiceCommand({ audioBlob = null, filename = "recording.webm", text = null }) {
  const form = new FormData();
  form.append("session_id", getSessionId());
  if (audioBlob) {
    form.append("audio", audioBlob, filename);
  }
  if (text && text.trim()) {
    form.append("text", text.trim());
  }

  const resp = await fetch("/api/agent/voice", {
    method: "POST",
    headers: { "X-Session-Id": getSessionId() },
    body: form,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

export function formatVND(amount) {
  return new Intl.NumberFormat("vi-VN").format(Number(amount || 0)) + "đ";
}
