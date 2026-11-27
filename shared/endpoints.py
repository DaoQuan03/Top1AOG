"""
shared/endpoints.py
Đường dẫn API cố định dùng chung giữa:
- Người A: ai_service/harness/store_client.py, ai_service/main.py
- Người B: store_backend/routers/*, store_backend/main.py, frontend/src/services/api.js

QUY TẮC: Khóa sửa đổi sau khi chốt sáng Ngày 1. Mọi thay đổi phải thống nhất qua PR.
"""

from typing import Dict

# ==============================================================================
# 1. PREFIX & HEADER CHUNG
# ==============================================================================

API_PREFIX = "/api/v1"

# Header dùng để truyền session_id giữa ai_service/frontend -> store_backend
# (giữ cho 6 *Args schema của LLM không phải tự sinh session_id)
SESSION_ID_HEADER = "X-Session-Id"


# ==============================================================================
# 2. 6 ENDPOINT CHO 6 TOOL CỐT LÕI (store_backend/routers/)
# ==============================================================================

# --- routers/products.py ---
# Tool 1: POST SearchProductsArgs -> SearchProductsResponse
SEARCH_PRODUCTS_ENDPOINT = f"{API_PREFIX}/products/search"

# Tool 2: POST GetProductInfoArgs -> ProductInfoResponse
GET_PRODUCT_INFO_ENDPOINT = f"{API_PREFIX}/products/info"

# --- routers/cart.py ---
# Tool 3: POST ManageCartArgs (Header: X-Session-Id) -> ManageCartResponse
MANAGE_CART_ENDPOINT = f"{API_PREFIX}/cart/manage"

# Tool 4: POST ApplyVouchersArgs (Header: X-Session-Id) -> ApplyVouchersResponse
APPLY_VOUCHERS_ENDPOINT = f"{API_PREFIX}/cart/vouchers"

# --- routers/orders.py ---
# Tool 5: POST PrepareCheckoutArgs (Header: X-Session-Id) -> PrepareCheckoutResponse
PREPARE_CHECKOUT_ENDPOINT = f"{API_PREFIX}/orders/checkout/prepare"

# Tool 6: POST ManageOrdersArgs (Header: X-Session-Id) -> ManageOrdersResponse
MANAGE_ORDERS_ENDPOINT = f"{API_PREFIX}/orders/manage"


# ==============================================================================
# 3. ENDPOINT RIÊNG CHO XÁC NHẬN MÃ PIN THANH TOÁN (Secure Handoff)
# ==============================================================================

# Frontend (PinConfirmModal.jsx) gọi trực tiếp sang store_backend, KHÔNG đi qua LLM
# POST ConfirmPinRequest -> ConfirmPinResponse
CONFIRM_PIN_ENDPOINT = f"{API_PREFIX}/orders/checkout/confirm-pin"


# ==============================================================================
# 4. MAP TIỆN ÍCH CHO STORE_CLIENT CỦA NGƯỜI A
# ==============================================================================

TOOL_ENDPOINT_MAP: Dict[str, str] = {
    "search_products": SEARCH_PRODUCTS_ENDPOINT,
    "get_product_info": GET_PRODUCT_INFO_ENDPOINT,
    "manage_cart": MANAGE_CART_ENDPOINT,
    "apply_vouchers": APPLY_VOUCHERS_ENDPOINT,
    "prepare_checkout": PREPARE_CHECKOUT_ENDPOINT,
    "manage_orders": MANAGE_ORDERS_ENDPOINT,
}
