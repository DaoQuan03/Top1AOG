"""
shared/schemas.py
Hợp đồng dữ liệu (Data Contract) dùng chung giữa:
- Người A: ai_service/llm, ai_service/harness, ai_service/main.py
- Người B: ai_service/voice, store_backend, frontend (WebSocket)

QUY TẮC: Khóa sửa đổi sau khi chốt sáng Ngày 1. Mọi thay đổi phải thống nhất qua PR.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


# ==============================================================================
# 1. VOICE AI I/O (Người B xuất -> Người A nhận)
# ==============================================================================

class ASRResult(BaseModel):
    """Đầu ra chuẩn của ai_service/voice/vad_asr.py + normalizer.py."""
    raw_text: str = Field(..., description="Văn bản thô do PhoWhisper/Whisper nhận diện.")
    normalized_text: str = Field(..., description="Văn bản sau khi chuẩn hóa tiếng lóng giá tiền và tên hãng.")
    avg_logprob: float = Field(..., description="Độ tự tin trung bình của ASR (dùng cho Guardrail).")
    no_speech_prob: float = Field(default=0.0, ge=0.0, le=1.0, description="Xác suất đoạn âm thanh không có giọng nói.")
    duration_sec: float = Field(default=0.0, ge=0.0, description="Thời lượng đoạn nói (giây).")
    latency_ms: int = Field(default=0, ge=0, description="Thời gian xử lý VAD + ASR (ms).")
    applied_normalizations: List[str] = Field(
        default_factory=list,
        description="Danh sách các quy đổi đã áp dụng (vd: 'hai củ -> 2000000') để hiện lên HarnessLog."
    )


class TTSRequest(BaseModel):
    """Đầu vào cho ai_service/voice/tts.py."""
    text: str = Field(..., min_length=1, description="Nội dung ngắn gọn cần đọc ra loa.")
    voice: Optional[str] = Field(default=None, description="Ghi đè giọng Edge-TTS nếu cần, mặc định đọc từ config.")
    rate: Optional[str] = Field(default=None, description="Tốc độ đọc (vd: '+10%'), mặc định đọc từ config.")


class TTSResult(BaseModel):
    """Đầu ra của ai_service/voice/tts.py."""
    audio_url: Optional[str] = Field(default=None, description="Đường dẫn file audio phục vụ Frontend.")
    audio_base64: Optional[str] = Field(default=None, description="Dữ liệu audio mã hóa base64 nếu gửi qua WS.")
    duration_sec: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0, description="Thời gian tổng hợp TTS (ms).")


# ==============================================================================
# 2. CORE DOMAIN ENTITIES (Mock Store DB & Catalog)
# ==============================================================================

class ProductReview(BaseModel):
    review_id: str
    author: str
    rating: float = Field(..., ge=1.0, le=5.0)
    comment: str
    sentiment: Literal["positive", "neutral", "negative"] = "positive"
    created_at: Optional[str] = None


class ProductItem(BaseModel):
    product_id: str
    name: str
    brand: str
    category: str
    price: int = Field(..., gt=0, description="Giá bán dạng số nguyên VNĐ.")
    original_price: Optional[int] = Field(default=None, gt=0)
    rating: float = Field(..., ge=0.0, le=5.0)
    sold_count: int = Field(default=0, ge=0)
    is_mall: bool = Field(default=False, description="Nhãn gian hàng chính hãng (Shopee Mall / Tiki Trading).")
    location: str = Field(..., description="Nơi bán (Hà Nội, TP.HCM, Đà Nẵng...).")
    thumbnail_url: str
    variants: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Các phân loại có sẵn, vd: {'color': ['Đen', 'Trắng'], 'size': ['40', '41']}."
    )
    description: Optional[str] = None
    stock: int = Field(default=100, ge=0)


class VoucherInfo(BaseModel):
    code: str
    description: str
    discount_type: Literal["fixed", "percent", "freeship"]
    discount_value: int = Field(..., gt=0, description="Số tiền VNĐ hoặc phần trăm (1-100).")
    min_order_value: int = Field(default=0, ge=0)
    max_discount: Optional[int] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_voucher_value(self) -> "VoucherInfo":
        if self.discount_type == "percent" and self.discount_value > 100:
            raise ValueError(f"Voucher dạng 'percent' không được có discount_value > 100 (nhận {self.discount_value}).")
        return self


class CartItem(BaseModel):
    product_id: str
    name: str
    brand: str
    unit_price: int = Field(..., gt=0)
    quantity: int = Field(..., ge=1)
    selected_variants: Dict[str, str] = Field(
        default_factory=dict,
        description="Biến thể đã chọn, vd: {'color': 'Đen', 'size': '41'}."
    )
    thumbnail_url: Optional[str] = None
    subtotal: int = Field(..., gt=0)


class CartState(BaseModel):
    items: List[CartItem] = Field(default_factory=list)
    applied_vouchers: List[str] = Field(default_factory=list)
    subtotal: int = Field(default=0, ge=0)
    discount_amount: int = Field(default=0, ge=0)
    shipping_fee: int = Field(default=0, ge=0)
    final_total: int = Field(default=0, ge=0)


class OrderStatus(str, Enum):
    PENDING_CONFIRMATION = "pending_confirmation"
    CONFIRMED = "confirmed"
    SHIPPING = "shipping"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class OrderInfo(BaseModel):
    order_id: str
    items: List[CartItem]
    subtotal: int = Field(..., ge=0)
    discount_amount: int = Field(default=0, ge=0)
    shipping_fee: int = Field(default=0, ge=0)
    final_total: int = Field(..., ge=0)
    payment_method: Literal["COD", "ShopeePay", "Card"]
    shipping_address: str
    shipping_method: Literal["Hỏa tốc", "Nhanh", "Tiết kiệm"]
    status: OrderStatus
    cancel_reason: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CatalogSummary(BaseModel):
    """Schema cho file catalog_summary.json do Người B xuất để A và B cùng sinh dataset."""
    categories: List[str]
    brands: List[str]
    locations: List[str]
    variant_templates: Dict[str, Dict[str, List[str]]]
    vouchers: List[VoucherInfo]
    sample_products: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Danh sách ngắn gọn (id, name, brand, price, category) làm ngữ cảnh cho Teacher LLM."
    )


# ==============================================================================
# 3. INPUT 6 TOOL CỐT LÕI (Kèm Pydantic Validator bắt ràng buộc chéo)
# ==============================================================================

class SearchProductsArgs(BaseModel):
    """Tool 1: Tìm kiếm, lọc đa điều kiện và sắp xếp sản phẩm."""
    app: str = Field(default="shopee", description="Nền tảng mua sắm mặc định.")
    keyword: Optional[str] = None
    brand: Optional[str] = None
    category: Optional[str] = None
    min_price: Optional[int] = Field(default=None, gt=0)
    max_price: Optional[int] = Field(default=None, gt=0)
    min_rating: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    is_mall: Optional[bool] = None
    location: Optional[str] = None
    variants: Optional[Dict[str, str]] = None
    sort_by: Optional[Literal["price_asc", "price_desc", "rating_desc", "bestseller"]] = None
    limit: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_search_constraints(self) -> "SearchProductsArgs":
        if not any(v and v.strip() for v in [self.keyword, self.brand, self.category, self.sort_by]):
            raise ValueError(
                "Phải cung cấp ít nhất 1 tiêu chí trong nhóm: keyword, brand, category hoặc sort_by."
            )
        if self.min_price is not None and self.max_price is not None:
            if self.min_price > self.max_price:
                raise ValueError(
                    f"min_price ({self.min_price}) không được lớn hơn max_price ({self.max_price})."
                )
        return self


class GetProductInfoArgs(BaseModel):
    """Tool 2: Xem thông tin chi tiết và tóm tắt đánh giá sản phẩm."""
    product_id: str = Field(..., min_length=1)
    include_reviews: bool = Field(default=True)
    review_filter: Literal["all", "positive", "negative"] = Field(default="all")

    @model_validator(mode="after")
    def validate_product_id(self) -> "GetProductInfoArgs":
        if not self.product_id.strip():
            raise ValueError("product_id không được để trống hoặc chỉ chứa khoảng trắng.")
        return self


class ManageCartArgs(BaseModel):
    """Tool 3: Thêm, sửa số lượng/biến thể, xóa hoặc xem giỏ hàng."""
    action: Literal["add", "update", "remove", "view"]
    product_id: Optional[str] = None
    quantity: Optional[int] = Field(default=None, ge=1)
    variants: Optional[Dict[str, str]] = None

    @model_validator(mode="after")
    def validate_cart_constraints(self) -> "ManageCartArgs":
        if self.action == "view":
            return self

        if not (self.product_id and self.product_id.strip()):
            raise ValueError(f"Hành động '{self.action}' bắt buộc phải có product_id.")

        if self.action == "add":
            if self.quantity is None:
                self.quantity = 1
        elif self.action == "update":
            if self.quantity is None and not self.variants:
                raise ValueError(
                    "Hành động 'update' bắt buộc có ít nhất 1 trường thay đổi: quantity hoặc variants."
                )
        return self


class ApplyVouchersArgs(BaseModel):
    """Tool 4: Tự động áp mã giảm giá tối ưu hoặc nhập mã cụ thể."""
    auto_best: bool = Field(default=True)
    voucher_code: Optional[str] = None

    @model_validator(mode="after")
    def validate_voucher_constraints(self) -> "ApplyVouchersArgs":
        if not self.auto_best and not (self.voucher_code and self.voucher_code.strip()):
            raise ValueError("Khi auto_best=False, bắt buộc phải cung cấp voucher_code.")
        return self


class PrepareCheckoutArgs(BaseModel):
    """Tool 5: Chuẩn bị đơn đặt hàng (Guardrail luôn dừng chờ xác nhận/PIN ở bước cuối)."""
    payment_method: Literal["COD", "ShopeePay", "Card"]
    address_label: Optional[str] = Field(
        default=None,
        description="Nhãn địa chỉ (vd: 'Nhà riêng', 'Công ty'); rỗng sẽ dùng địa chỉ mặc định."
    )
    shipping_method: Literal["Hỏa tốc", "Nhanh", "Tiết kiệm"] = Field(default="Nhanh")
    item_ids: Optional[List[str]] = Field(
        default=None,
        description="Danh sách product_id muốn thanh toán; rỗng sẽ lấy toàn bộ giỏ hàng."
    )


class ManageOrdersArgs(BaseModel):
    """Tool 6: Xem danh sách, kiểm tra trạng thái hoặc hủy đơn hàng."""
    action: Literal["list", "status", "cancel"]
    order_id: Optional[str] = None
    cancel_reason: Optional[str] = None

    @model_validator(mode="after")
    def validate_order_constraints(self) -> "ManageOrdersArgs":
        if self.action in ("status", "cancel") and not (self.order_id and self.order_id.strip()):
            raise ValueError(f"Hành động '{self.action}' bắt buộc phải có order_id.")
        if self.action == "cancel" and not (self.cancel_reason and self.cancel_reason.strip()):
            raise ValueError("Hành động 'cancel' bắt buộc phải có cancel_reason.")
        return self


# ==============================================================================
# 4. OUTPUT 6 TOOL & SECURE HANDOFF PIN (store_backend -> ai_service)
# ==============================================================================

class SearchProductsResponse(BaseModel):
    items: List[ProductItem] = Field(default_factory=list)
    total_found: int = Field(default=0, ge=0)
    applied_filters: Dict[str, Any] = Field(default_factory=dict)
    # Trường phục vụ vòng lặp tự sửa lỗi ASR khi tìm rỗng
    suggested_brands: List[str] = Field(
        default_factory=list,
        description="Gợi ý tên hãng gần âm từ Fuzzy Match khi kết quả rỗng (vd: 'Nai' -> ['Nike'])."
    )
    hint: Optional[str] = Field(
        default=None,
        description="Thông điệp gợi ý có cấu trúc để Harness đẩy ngược cho LLM tự sửa."
    )


class ProductInfoResponse(BaseModel):
    product: ProductItem
    reviews: List[ProductReview] = Field(default_factory=list)
    review_summary_stats: Dict[str, int] = Field(
        default_factory=dict,
        description="Thống kê số lượng đánh giá, vd: {'positive': 42, 'negative': 3}."
    )


class ManageCartResponse(BaseModel):
    status: Literal["ok", "missing_variants", "out_of_stock", "not_found"] = "ok"
    cart: CartState
    message: str
    # Phục vụ Guardrail hỏi lại đúng biến thể còn thiếu
    missing_variants: List[str] = Field(default_factory=list, description="vd: ['size', 'color']")
    available_variants: Dict[str, List[str]] = Field(default_factory=dict)


class ApplyVouchersResponse(BaseModel):
    status: Literal["ok", "invalid_code", "min_order_not_met", "empty_cart"] = "ok"
    applied_vouchers: List[VoucherInfo] = Field(default_factory=list)
    cart: CartState
    message: str


class PrepareCheckoutResponse(BaseModel):
    status: Literal["ready_for_confirm", "empty_cart", "missing_address"] = "ready_for_confirm"
    checkout_session_id: Optional[str] = None
    items: List[CartItem] = Field(default_factory=list)
    subtotal: int = Field(default=0, ge=0)
    discount_amount: int = Field(default=0, ge=0)
    shipping_fee: int = Field(default=0, ge=0)
    final_total: int = Field(default=0, ge=0)
    payment_method: Literal["COD", "ShopeePay", "Card"]
    shipping_address: Optional[str] = None
    shipping_method: Literal["Hỏa tốc", "Nhanh", "Tiết kiệm"] = "Nhanh"
    requires_pin_confirm: bool = Field(
        default=True,
        description="Luôn True cho bước thanh toán để kích hoạt Secure Handoff trên Frontend."
    )
    message: str


class ConfirmPinRequest(BaseModel):
    """Người dùng nhập trực tiếp trên PinConfirmModal (Frontend -> store_backend, KHÔNG đi qua LLM)."""
    session_id: str
    checkout_session_id: str
    pin_code: str = Field(..., min_length=4, max_length=6, description="Mã PIN xác nhận trên UI.")


class ConfirmPinResponse(BaseModel):
    status: Literal["confirmed", "invalid_pin", "expired"]
    order: Optional[OrderInfo] = None
    message: str


class ManageOrdersResponse(BaseModel):
    status: Literal["ok", "not_found", "cannot_cancel"] = "ok"
    orders: List[OrderInfo] = Field(default_factory=list)
    order: Optional[OrderInfo] = None
    message: str


# ==============================================================================
# 5. AGENT HARNESS STATE, GUARDRAIL & TURN I/O (Người A)
# ==============================================================================

class ToolCallPayload(BaseModel):
    name: Literal[
        "search_products",
        "get_product_info",
        "manage_cart",
        "apply_vouchers",
        "prepare_checkout",
        "manage_orders",
    ]
    arguments: Dict[str, Any] = Field(default_factory=dict)


class GuardrailDecisionType(str, Enum):
    EXECUTE = "EXECUTE"
    EXECUTE_WITH_IMPLICIT_CONFIRM = "EXECUTE_WITH_IMPLICIT_CONFIRM"
    CLARIFY = "CLARIFY"
    CONFIRM_PIN = "CONFIRM_PIN"
    CONFIRM_CANCEL = "CONFIRM_CANCEL"
    BLOCK = "BLOCK"


class GuardrailDecision(BaseModel):
    decision: GuardrailDecisionType
    risk_level: Literal[0, 1, 2]
    reason: str
    question: Optional[str] = None
    options: List[Dict[str, Any]] = Field(default_factory=list)
    missing_fields: List[str] = Field(default_factory=list)


class PendingAction(BaseModel):
    """Lưu hành động bị Guardrail tạm dừng (Interrupt) chờ người dùng xác nhận."""
    tool_call: ToolCallPayload
    checkout_session_id: Optional[str] = None
    summary_text: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProductBrief(BaseModel):
    """Bản rút gọn sản phẩm lưu trong Session State để tiết kiệm token prompt."""
    index: int = Field(..., ge=1, description="Thứ tự hiển thị trên màn hình (1, 2, 3...) để hiểu 'cái số 2'.")
    product_id: str
    name: str
    brand: str
    price: int
    rating: float
    variants: Dict[str, List[str]] = Field(default_factory=dict)


class SessionState(BaseModel):
    session_id: str
    last_viewed_products: List[ProductBrief] = Field(default_factory=list)
    active_filters: Dict[str, Any] = Field(default_factory=dict)
    cart: CartState = Field(default_factory=CartState)
    default_address: Optional[str] = Field(default=None, description="Địa chỉ nhận hàng mặc định của người dùng.")
    pending_action: Optional[PendingAction] = None
    clarify_count: int = Field(default=0, ge=0, description="Đếm số lần hỏi lại liên tiếp (tối đa theo policies.yaml).")
    history: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Lịch sử hội thoại rút gọn (role, content) cho đa lượt."
    )


class HarnessStepLog(BaseModel):
    """Ghi lại từng bước trong vòng lặp Harness để hiển thị trên HarnessLog.jsx."""
    step: int = Field(..., ge=1)
    stage: Literal[
        "ASR",
        "CONTEXT",
        "LLM",
        "VALIDATOR",
        "GUARDRAIL",
        "TOOL_EXEC",
        "SELF_CORRECTION",
        "INTERRUPT",
        "TTS",
    ]
    status: Literal["running", "success", "warning", "blocked", "error"]
    detail: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentTurnResponse(BaseModel):
    """Kết quả trả về cuối cùng sau khi kết thúc 1 lượt nói."""
    session_id: str
    asr: Optional[ASRResult] = None
    reply_text: str
    tts: Optional[TTSResult] = None
    status: Literal["done", "clarify", "require_pin_confirm", "require_cancel_confirm", "max_steps_reached"]
    steps: List[HarnessStepLog] = Field(default_factory=list)
    latency_ms: int = Field(default=0, ge=0)


# ==============================================================================
# 6. WEBSOCKET EVENTS (ai_service / store_backend -> Frontend)
# ==============================================================================

class WSEventType(str, Enum):
    SHOW_PRODUCTS = "SHOW_PRODUCTS"               # Payload: SearchProductsResponse
    SHOW_PRODUCT_DETAIL = "SHOW_PRODUCT_DETAIL"   # Payload: ProductInfoResponse
    UPDATE_CART = "UPDATE_CART"                   # Payload: CartState
    UPDATE_ORDER = "UPDATE_ORDER"                 # Payload: ManageOrdersResponse hoặc OrderInfo
    SHOW_HARNESS_STEP = "SHOW_HARNESS_STEP"       # Payload: HarnessStepLog
    REQUIRE_PIN_CONFIRM = "REQUIRE_PIN_CONFIRM"   # Payload: PrepareCheckoutResponse
    PLAY_TTS_AUDIO = "PLAY_TTS_AUDIO"             # Payload: TTSResult
    AGENT_REPLY = "AGENT_REPLY"                   # Payload: AgentTurnResponse
    ERROR = "ERROR"                               # Payload: {"code": str, "message": str}


class WSEvent(BaseModel):
    event_type: WSEventType
    session_id: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ==============================================================================
# 7. MAP TIỆN ÍCH CHO VALIDATOR CỦA NGƯỜI A
# ==============================================================================

TOOL_ARGS_SCHEMA_MAP = {
    "search_products": SearchProductsArgs,
    "get_product_info": GetProductInfoArgs,
    "manage_cart": ManageCartArgs,
    "apply_vouchers": ApplyVouchersArgs,
    "prepare_checkout": PrepareCheckoutArgs,
    "manage_orders": ManageOrdersArgs,
}