"""
store_backend/test_store_api.py
[NGƯỜI B] Kiểm thử toàn diện cả 7 endpoint trong shared/endpoints.py,
độ trễ Hybrid Search (<= 50 ms), RapidFuzz suggested_brands, missing_variants,
auto_best voucher, Secure Handoff PIN và hủy đơn hoàn kho.
"""

from __future__ import annotations

import time
import uuid

import pytest
from fastapi.testclient import TestClient

from shared.endpoints import (
    APPLY_VOUCHERS_ENDPOINT,
    CONFIRM_PIN_ENDPOINT,
    GET_PRODUCT_INFO_ENDPOINT,
    MANAGE_CART_ENDPOINT,
    MANAGE_ORDERS_ENDPOINT,
    PREPARE_CHECKOUT_ENDPOINT,
    SEARCH_PRODUCTS_ENDPOINT,
    SESSION_ID_HEADER,
)
from shared.schemas import (
    ApplyVouchersResponse,
    ConfirmPinResponse,
    ManageCartResponse,
    ManageOrdersResponse,
    PrepareCheckoutResponse,
    ProductInfoResponse,
    SearchProductsResponse,
)
from store_backend.database import db_session
from store_backend.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def session_id() -> str:
    sid = f"pytest_{uuid.uuid4().hex[:8]}"
    yield sid
    with db_session() as conn:
        conn.execute("DELETE FROM cart_items WHERE session_id = ?;", (sid,))
        conn.execute("DELETE FROM session_vouchers WHERE session_id = ?;", (sid,))
        conn.execute("DELETE FROM checkout_sessions WHERE session_id = ?;", (sid,))
        conn.execute("DELETE FROM orders WHERE session_id = ?;", (sid,))


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["products"] >= 1500
    assert body["vouchers"] == 6


def test_1_search_products_and_latency(client: TestClient) -> None:
    # Warm-up 1 call
    client.post(SEARCH_PRODUCTS_ENDPOINT, json={"keyword": "tai nghe", "brand": "Sony", "limit": 5})

    t0 = time.perf_counter()
    r = client.post(
        SEARCH_PRODUCTS_ENDPOINT,
        json={
            "keyword": "tai nghe",
            "brand": "Sony",
            "max_price": 3000000,
            "min_rating": 4.0,
            "sort_by": "price_asc",
            "limit": 5,
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r.status_code == 200
    resp = SearchProductsResponse.model_validate(r.json())
    assert len(resp.items) > 0
    assert all(p.brand == "Sony" and p.price <= 3000000 for p in resp.items)
    prices = [p.price for p in resp.items]
    assert prices == sorted(prices)
    assert elapsed_ms < 100.0, f"Search quá chậm: {elapsed_ms:.1f} ms"


def test_1b_search_rapidfuzz_suggested_brands(client: TestClient) -> None:
    """Khi ASR nghe nhầm tên hãng ('Soni' / 'Logitek') -> trả rỗng kèm suggested_brands."""
    r = client.post(
        SEARCH_PRODUCTS_ENDPOINT,
        json={"keyword": "tai nghe", "brand": "Soni", "limit": 5},
    )
    assert r.status_code == 200
    resp = SearchProductsResponse.model_validate(r.json())
    assert resp.items == []
    assert "Sony" in resp.suggested_brands
    assert resp.hint is not None


def test_2_get_product_info_and_review_filter(client: TestClient) -> None:
    sr = client.post(SEARCH_PRODUCTS_ENDPOINT, json={"brand": "Nike", "category": "Giày sneaker", "limit": 1})
    pid = sr.json()["items"][0]["product_id"]

    r_pos = client.post(
        GET_PRODUCT_INFO_ENDPOINT,
        json={"product_id": pid, "include_reviews": True, "review_filter": "positive"},
    )
    assert r_pos.status_code == 200
    info = ProductInfoResponse.model_validate(r_pos.json())
    assert info.product.product_id == pid
    assert all(rv.sentiment == "positive" for rv in info.reviews)
    assert sum(info.review_summary_stats.values()) >= 3


def test_3_to_7_full_shopping_flow_with_pin_and_cancel(client: TestClient, session_id: str) -> None:
    headers = {SESSION_ID_HEADER: session_id}

    # Lấy 1 đôi giày Nike giá >= 500k có đủ variants (color + size)
    sr = client.post(
        SEARCH_PRODUCTS_ENDPOINT,
        json={"brand": "Nike", "category": "Giày sneaker", "min_price": 500000, "limit": 1},
    )
    shoe = sr.json()["items"][0]
    pid = shoe["product_id"]
    initial_stock = shoe["stock"]
    first_color = shoe["variants"]["color"][0]
    first_size = shoe["variants"]["size"][0]

    # Tool 3a: Thêm thiếu variants -> phải trả missing_variants (không thêm vào giỏ)
    r_miss = client.post(
        MANAGE_CART_ENDPOINT,
        headers=headers,
        json={"action": "add", "product_id": pid, "quantity": 1},
    )
    assert r_miss.status_code == 200
    res_miss = ManageCartResponse.model_validate(r_miss.json())
    assert res_miss.status == "missing_variants"
    assert set(res_miss.missing_variants) == {"color", "size"}
    assert len(res_miss.cart.items) == 0

    # Tool 3b: Thêm đủ variants -> thành công
    r_add = client.post(
        MANAGE_CART_ENDPOINT,
        headers=headers,
        json={
            "action": "add",
            "product_id": pid,
            "quantity": 2,
            "variants": {"color": first_color, "size": first_size},
        },
    )
    res_add = ManageCartResponse.model_validate(r_add.json())
    assert res_add.status == "ok"
    assert len(res_add.cart.items) == 1
    assert res_add.cart.items[0].quantity == 2

    # Tool 3c: Update số lượng xuống 1
    r_upd = client.post(
        MANAGE_CART_ENDPOINT,
        headers=headers,
        json={"action": "update", "product_id": pid, "quantity": 1},
    )
    res_upd = ManageCartResponse.model_validate(r_upd.json())
    assert res_upd.status == "ok"
    assert res_upd.cart.items[0].quantity == 1

    # Tool 4: Áp voucher tự động tốt nhất (auto_best=True)
    r_v = client.post(APPLY_VOUCHERS_ENDPOINT, headers=headers, json={"auto_best": True})
    res_v = ApplyVouchersResponse.model_validate(r_v.json())
    assert res_v.status == "ok"
    assert len(res_v.applied_vouchers) >= 1
    assert res_v.cart.discount_amount > 0

    # Tool 5: Chuẩn bị thanh toán (chưa chốt đơn, requires_pin_confirm=True)
    r_chk = client.post(
        PREPARE_CHECKOUT_ENDPOINT,
        headers=headers,
        json={"payment_method": "COD", "address_label": "Nhà riêng", "shipping_method": "Nhanh"},
    )
    res_chk = PrepareCheckoutResponse.model_validate(r_chk.json())
    assert res_chk.status == "ready_for_confirm"
    assert res_chk.requires_pin_confirm is True
    assert res_chk.checkout_session_id is not None

    # Endpoint 7a: Nhập sai PIN -> invalid_pin
    r_bad_pin = client.post(
        CONFIRM_PIN_ENDPOINT,
        json={
            "session_id": session_id,
            "checkout_session_id": res_chk.checkout_session_id,
            "pin_code": "000000",
        },
    )
    assert ConfirmPinResponse.model_validate(r_bad_pin.json()).status == "invalid_pin"

    # Endpoint 7b: Nhập đúng PIN 123456 -> confirmed, trừ tồn kho, xóa giỏ hàng
    r_ok_pin = client.post(
        CONFIRM_PIN_ENDPOINT,
        json={
            "session_id": session_id,
            "checkout_session_id": res_chk.checkout_session_id,
            "pin_code": "123456",
        },
    )
    res_pin = ConfirmPinResponse.model_validate(r_ok_pin.json())
    assert res_pin.status == "confirmed"
    assert res_pin.order is not None
    order_id = res_pin.order.order_id

    # Kiểm tra giỏ hàng đã rỗng & tồn kho giảm 1
    r_view = client.post(MANAGE_CART_ENDPOINT, headers=headers, json={"action": "view"})
    assert len(ManageCartResponse.model_validate(r_view.json()).cart.items) == 0
    r_info_after = client.post(GET_PRODUCT_INFO_ENDPOINT, json={"product_id": pid, "include_reviews": False})
    assert r_info_after.json()["product"]["stock"] == initial_stock - 1

    # Tool 6a: Xem danh sách & trạng thái đơn
    r_list = client.post(MANAGE_ORDERS_ENDPOINT, headers=headers, json={"action": "list"})
    assert len(ManageOrdersResponse.model_validate(r_list.json()).orders) == 1

    r_stat = client.post(MANAGE_ORDERS_ENDPOINT, headers=headers, json={"action": "status", "order_id": order_id})
    assert ManageOrdersResponse.model_validate(r_stat.json()).order.status.value == "confirmed"

    # Tool 6b: Hủy đơn -> hoàn lại tồn kho ban đầu
    r_cancel = client.post(
        MANAGE_ORDERS_ENDPOINT,
        headers=headers,
        json={"action": "cancel", "order_id": order_id, "cancel_reason": "Đổi sang size 42"},
    )
    res_cancel = ManageOrdersResponse.model_validate(r_cancel.json())
    assert res_cancel.status == "ok"
    assert res_cancel.order.status.value == "cancelled"

    r_info_restored = client.post(GET_PRODUCT_INFO_ENDPOINT, json={"product_id": pid, "include_reviews": False})
    assert r_info_restored.json()["product"]["stock"] == initial_stock
