"""Chỉ gọi API theo contract; không import database hay sửa dữ liệu của B."""
import os

import httpx

from ai_service.llm.prompt_loader import load_policies
from shared.endpoints import SESSION_ID_HEADER, TOOL_ENDPOINT_MAP
from shared.schemas import (
    ApplyVouchersResponse, ManageCartResponse, ManageOrdersResponse,
    PrepareCheckoutResponse, ProductInfoResponse, SearchProductsResponse,
)

RESPONSE_SCHEMAS = {
    "search_products": SearchProductsResponse,
    "get_product_info": ProductInfoResponse,
    "manage_cart": ManageCartResponse,
    "apply_vouchers": ApplyVouchersResponse,
    "prepare_checkout": PrepareCheckoutResponse,
    "manage_orders": ManageOrdersResponse,
}


class StoreContractError(RuntimeError):
    """Response lỗi sau khi gọi API: dừng, không thử lại thao tác có tác dụng phụ."""


class StoreClient:
    def __init__(self, *, transport=None, base_url=None):
        self.base_url = (base_url if base_url is not None else os.getenv("STORE_BASE_URL", "")).rstrip("/")
        self.http = httpx.AsyncClient(
            timeout=load_policies()["http"]["timeout_seconds"], transport=transport,
        )

    async def call(self, name, arguments, session_id):
        if not self.base_url:
            raise ValueError("Thiếu STORE_BASE_URL trong .env.")
        result = await self.http.post(
            self.base_url + TOOL_ENDPOINT_MAP[name],
            headers={SESSION_ID_HEADER: session_id}, json=arguments,
        )
        result.raise_for_status()
        try:
            return RESPONSE_SCHEMAS[name].model_validate(result.json())
        except ValueError as exc:
            raise StoreContractError(f"Store trả response sai contract cho {name}") from exc

    async def close(self):
        await self.http.aclose()
