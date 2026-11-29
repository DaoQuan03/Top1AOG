"""
store_backend/routers/products.py
[NGƯỜI B] Tool 1 (search_products) & Tool 2 (get_product_info).
Khớp 100% đường dẫn trong shared/endpoints.py và schema trong shared/schemas.py.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException

from shared.endpoints import (
    GET_PRODUCT_INFO_ENDPOINT,
    SEARCH_PRODUCTS_ENDPOINT,
    SESSION_ID_HEADER,
)
from shared.schemas import (
    GetProductInfoArgs,
    ProductInfoResponse,
    ProductItem,
    ProductReview,
    SearchProductsArgs,
    SearchProductsResponse,
    WSEventType,
)
from store_backend.database import db_session
from store_backend.search_engine import search_products
from store_backend.ws_manager import ws_manager

router = APIRouter(tags=["Products"])


@router.post(SEARCH_PRODUCTS_ENDPOINT, response_model=SearchProductsResponse)
async def api_search_products(
    args: SearchProductsArgs,
    x_session_id: Optional[str] = Header(default=None, alias=SESSION_ID_HEADER),
) -> SearchProductsResponse:
    response = search_products(args)
    if x_session_id:
        await ws_manager.broadcast(
            x_session_id,
            WSEventType.SHOW_PRODUCTS,
            response.model_dump(mode="json"),
        )
    return response


@router.post(GET_PRODUCT_INFO_ENDPOINT, response_model=ProductInfoResponse)
async def api_get_product_info(
    args: GetProductInfoArgs,
    x_session_id: Optional[str] = Header(default=None, alias=SESSION_ID_HEADER),
) -> ProductInfoResponse:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM products WHERE product_id = ?;",
            (args.product_id.strip(),),
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy sản phẩm có mã '{args.product_id}'.",
            )

        variants_raw = row["variants"]
        variants = json.loads(variants_raw) if isinstance(variants_raw, str) else (variants_raw or {})
        product = ProductItem(
            product_id=row["product_id"],
            name=row["name"],
            brand=row["brand"],
            category=row["category"],
            price=int(row["price"]),
            original_price=int(row["original_price"]) if row["original_price"] is not None else None,
            rating=float(row["rating"]),
            sold_count=int(row["sold_count"]),
            is_mall=bool(row["is_mall"]),
            location=row["location"],
            thumbnail_url=row["thumbnail_url"],
            variants=variants,
            description=row["description"],
            stock=int(row["stock"]),
        )

        review_rows = conn.execute(
            "SELECT * FROM reviews WHERE product_id = ? ORDER BY created_at DESC;",
            (product.product_id,),
        ).fetchall()

        stats: Dict[str, int] = {"positive": 0, "neutral": 0, "negative": 0}
        all_reviews: List[ProductReview] = []
        for r in review_rows:
            sentiment = r["sentiment"]
            stats[sentiment] = stats.get(sentiment, 0) + 1
            all_reviews.append(
                ProductReview(
                    review_id=r["review_id"],
                    author=r["author"],
                    rating=float(r["rating"]),
                    comment=r["comment"],
                    sentiment=sentiment,
                    created_at=r["created_at"],
                )
            )

        if not args.include_reviews:
            filtered_reviews: List[ProductReview] = []
        elif args.review_filter == "all":
            filtered_reviews = all_reviews
        else:
            filtered_reviews = [rv for rv in all_reviews if rv.sentiment == args.review_filter]

    response = ProductInfoResponse(
        product=product,
        reviews=filtered_reviews,
        review_summary_stats=stats,
    )
    if x_session_id:
        await ws_manager.broadcast(
            x_session_id,
            WSEventType.SHOW_PRODUCT_DETAIL,
            response.model_dump(mode="json"),
        )
    return response
