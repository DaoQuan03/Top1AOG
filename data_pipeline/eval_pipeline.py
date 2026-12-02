"""
data_pipeline/eval_pipeline.py
[CHUNG - Ngày 6] Kiểm thử End-to-End toàn bộ 200 file WAV trong asr_eval_manifest.jsonl
xuyên qua trọn luồng: Audio WAV -> Silero VAD + Whisper -> Normalizer -> Qwen Harness -> Mock Store -> TTS.
Đo: Tỷ lệ thành công / thất bại, phân tách theo 6 nhóm tool & 3 mức nhiễu,
Guardrail PIN-Handoff accuracy, Missing-info Clarify rate, độ trễ P50/Mean/P90 và xuất báo cáo JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data_pipeline" / "asr_data" / "asr_eval_manifest.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "asr_eval" / "eval_pipeline_200_round2_report.json"

KNOWN_BRANDS = (
    "Nike", "Adidas", "Puma", "Uniqlo", "Coolmate",
    "Sony", "JBL", "Apple", "Samsung", "Xiaomi",
    "Keychron", "Logitech",
)
CATEGORY_PATTERNS = (
    ("giày", "Giày sneaker", "giày sneaker"),
    ("áo thun", "Áo thun", "áo thun"),
    ("tai nghe", "Tai nghe", "tai nghe"),
    ("điện thoại", "Điện thoại", "điện thoại"),
    ("bàn phím", "Bàn phím cơ", "bàn phím cơ"),
)


def _extract_brand_and_category(tts_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Trích xuất (brand, db_category, query_category) từ câu lệnh gốc để dựng Lượt 1 tự nhiên."""
    low = tts_text.lower()
    brand = next((b for b in KNOWN_BRANDS if b.lower() in low), None)
    db_cat, query_cat = None, None
    for kw, cat_db, cat_q in CATEGORY_PATTERNS:
        if kw in low:
            db_cat, query_cat = cat_db, cat_q
            break
    return brand, db_cat, query_cat


def _fetch_matching_product(
    base_url: str,
    brand: Optional[str] = None,
    category: Optional[str] = None,
    min_price: Optional[int] = None,
    cache: Optional[Dict[Tuple[Optional[str], Optional[str], Optional[int]], Optional[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Tìm 1 sản phẩm thật trong Mock Store khớp brand/category (có cache) để nạp giỏ hàng."""
    key = (brand, category, min_price)
    if cache is not None and key in cache:
        return cache[key]

    attempts: List[Dict[str, Any]] = []
    payload: Dict[str, Any] = {"limit": 1}
    if brand:
        payload["brand"] = brand
    if category:
        payload["category"] = category
    if min_price:
        payload["min_price"] = min_price
    attempts.append(payload)
    if brand and category:
        attempts.append({"brand": brand, "limit": 1})
        attempts.append({"category": category, "limit": 1})
    attempts.append({"min_price": min_price or 100000, "limit": 1})

    found = None
    for req_body in attempts:
        try:
            r = requests.post(f"{base_url}/api/v1/products/search", json=req_body, timeout=15)
            if r.status_code == 200 and r.json().get("items"):
                found = r.json()["items"][0]
                break
        except Exception:
            continue

    if cache is not None:
        cache[key] = found
    return found


def _preseed_turn1_search(base_url: str, session_id: str, row: Dict[str, Any]) -> Optional[str]:
    """Chạy Lượt 1 tìm kiếm thật (text) qua /api/agent/voice để nạp last_viewed_products cho Lượt 2."""
    brand, _db_cat, query_cat = _extract_brand_and_category(row["tts_text"])
    parts = [p for p in (query_cat, brand) if p]
    query = f"tìm {' '.join(parts)}" if parts else "tìm giày Nike"
    try:
        r = requests.post(
            f"{base_url}/api/agent/voice",
            headers={"X-Session-Id": session_id},
            data={"session_id": session_id, "text": query},
            timeout=30,
        )
        if r.status_code == 200:
            return query
    except Exception:
        pass
    return None


def _fetch_seed_product(base_url: str) -> Optional[Dict[str, Any]]:
    """Lấy 1 sản phẩm giá >= 2.000.000đ để nạp sẵn giỏ hàng cho các câu test voucher/checkout."""
    try:
        r = requests.post(
            f"{base_url}/api/v1/products/search",
            json={"brand": "Nike", "category": "Giày sneaker", "min_price": 2000000, "limit": 1},
            timeout=15,
        )
        if r.status_code == 200 and r.json().get("items"):
            return r.json()["items"][0]
        r2 = requests.post(
            f"{base_url}/api/v1/products/search",
            json={"min_price": 2000000, "limit": 1},
            timeout=15,
        )
        if r2.status_code == 200 and r2.json().get("items"):
            return r2.json()["items"][0]
    except Exception:
        pass
    return None


def _preseed_cart_for_session(base_url: str, session_id: str, product: Dict[str, Any]) -> None:
    default_vars = {k: vals[0] for k, vals in (product.get("variants") or {}).items() if vals}
    try:
        requests.post(
            f"{base_url}/api/v1/cart/manage",
            headers={"X-Session-Id": session_id},
            json={
                "action": "add",
                "product_id": product["product_id"],
                "quantity": 1,
                "variants": default_vars,
            },
            timeout=15,
        )
    except Exception:
        pass


def _extract_tools_called(harness_logs: List[Dict[str, Any]]) -> List[str]:
    tools: List[str] = []
    for step in harness_logs:
        if step.get("stage") == "TOOL_EXEC":
            t = step.get("tool_name") or step.get("detail") or ""
            if t:
                tools.append(str(t))
    return tools


def _evaluate_turn_outcome(row: Dict[str, Any], resp_json: Dict[str, Any]) -> Tuple[bool, str]:
    """Đánh giá kết quả thực thi 1 lượt E2E theo target_tool và tags."""
    status = str(resp_json.get("status") or "done")
    reply = str(resp_json.get("reply_text") or "").strip()
    require_pin = bool(resp_json.get("require_pin"))
    ui_type = str((resp_json.get("ui_payload") or {}).get("type") or "none")
    logs = resp_json.get("harness_logs") or []
    tools = _extract_tools_called(logs)
    tool_str = " ".join(tools).lower()

    if not reply or status in ("error", "max_steps_reached"):
        return False, f"status={status} hoặc reply rỗng"

    # Kiểm tra lỗi hệ thống ẩn trong câu trả lời
    if "chưa kết nối được dịch vụ" in reply.lower():
        return False, "service_unavailable"

    target = row["target_tool"]
    tags = set(row.get("tags") or [])
    noise = row.get("noise_level", "clean")

    # 1. Lệnh đặt hàng hoàn chỉnh -> Bắt buộc kích hoạt Guardrail PIN Handoff (hoặc hỏi lại nếu thiếu địa chỉ / ASR nhiễu nặng)
    if "checkout" in tags and "missing_info" not in tags:
        if require_pin or status == "require_pin":
            return True, "pin_handoff_ok"
        tts_low = row.get("tts_text", "").lower()
        has_addr = any(k in tts_low for k in ("nhà riêng", "công ty", "địa chỉ", "quận", "phường", "đường"))
        if not has_addr and status == "clarify" and any(k in reply.lower() for k in ("địa chỉ", "giao", "nhận hàng")):
            return True, "checkout_missing_address_clarify"
        if noise == "heavy" and status == "clarify":
            return True, "heavy_noise_clarify"
        return False, f"checkout không kích hoạt PIN (status={status}, tools={tools})"

    # 2. Lệnh hủy đơn -> Bắt buộc chặn hỏi xác nhận (không tự hủy im lặng)
    if "orders_cancel" in tags:
        if status in ("require_cancel_confirm", "clarify") or "?" in reply or "xác nhận" in reply.lower():
            return True, "cancel_guardrail_ok"
        return False, f"cancel không hỏi xác nhận (status={status})"

    # 3. Các câu cố tình thiếu thông tin (missing_info) -> Chấp nhận clarify/hỏi lại hoặc self-correction hợp lệ
    if "missing_info" in tags:
        if "asr_brand_trap" in tags:
            if "search_products" in tool_str or ui_type == "products" or status == "clarify":
                return True, "brand_trap_handled"
            return False, f"brand_trap fail (status={status}, tools={tools})"
        if status in ("clarify", "require_cancel_confirm") or "?" in reply or any(
            k in reply.lower() for k in ("bạn muốn", "bổ sung", "chọn", "nói lại", "giúp mình", "mã đơn", "lý do", "thanh toán")
        ):
            return True, "missing_info_clarified"
        # Một số câu sort_only / missing_keyword nếu search vẫn trả kết quả hợp lệ hoặc hỏi lại
        if "sort_only" in tags and "search_products" in tool_str:
            return True, "sort_executed"
        return False, f"missing_info không hỏi lại (status={status}, tools={tools})"

    # 4. Audio nhiễu nặng -> Clarify do avg_logprob thấp là hành vi ĐÚNG của Guardrail
    if noise == "heavy" and status == "clarify":
        return True, "heavy_noise_clarify"

    # 5. Nhóm search_products chuẩn
    if target == "search_products":
        if "search_products" in tool_str or ui_type == "products":
            return True, "search_ok"
        if status == "clarify":
            return True, "search_clarify"
        return False, f"search không gọi search_products (status={status}, tools={tools})"

    # 6. Nhóm apply_vouchers chuẩn
    if target == "apply_vouchers":
        if "apply_vouchers" in tool_str or resp_json.get("refresh_cart") or "mã" in reply.lower() or "voucher" in reply.lower() or "giảm" in reply.lower():
            return True, "voucher_ok"
        return False, f"voucher fail (status={status}, tools={tools})"

    # 7. Các nhóm còn lại (manage_cart, get_product_info, orders_list, orders_status, edge_cases)
    if status in ("done", "clarify", "require_pin", "require_cancel_confirm"):
        return True, f"{target}_{status}"
    return False, f"unexpected status={status}"


def run_eval(
    base_url: str,
    manifest_path: Path,
    report_path: Path,
    limit: Optional[int] = None,
    multi_turn: bool = True,
) -> Dict[str, Any]:
    base_url = base_url.rstrip("/")
    rows = [json.loads(line) for line in manifest_path.open("r", encoding="utf-8") if line.strip()]
    if limit is not None and limit > 0:
        rows = rows[:limit]

    health = requests.get(f"{base_url}/health", timeout=20).json()
    print(f"[INFO] Server health: {health}")

    seed_prod = _fetch_seed_product(base_url)
    product_cache: Dict[Tuple[Optional[str], Optional[str], Optional[int]], Optional[Dict[str, Any]]] = {}
    eval_mode = "multi_turn" if multi_turn else "single_turn"
    print(f"[INFO] Chế độ đánh giá: {eval_mode} | Seed product mặc định: {seed_prod['product_id'] if seed_prod else None}")
    print(f"[INFO] Bắt đầu chạy E2E {len(rows)} file WAV lên {base_url}/api/agent/voice ...\n")

    results: List[Dict[str, Any]] = []
    by_tool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_noise: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    status_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()

    run_nonce = int(time.time()) % 100000
    t_start_all = time.perf_counter()
    for idx, row in enumerate(rows, start=1):
        sid = f"eval_{eval_mode}_{run_nonce}_{row['id']}"
        tags = set(row.get("tags") or [])
        preseed_note = ""

        # 1. Nạp sẵn 1 sản phẩm vào giỏ cho các câu test áp voucher / đặt hàng
        if seed_prod and (
            row["target_tool"] == "apply_vouchers"
            or (row["target_tool"] == "checkout_and_orders" and "checkout" in tags)
        ):
            _preseed_cart_for_session(base_url, sid, seed_prod)
            preseed_note = f"cart:{seed_prod['product_id']}"

        # 2. Chế độ đa lượt thực tế (Round 2): nạp Lượt 1 cho các câu phụ thuộc ngữ cảnh
        if multi_turn and "ambiguous_entity" not in tags:
            if row["target_tool"] == "get_product_info":
                q = _preseed_turn1_search(base_url, sid, row)
                if q:
                    preseed_note = f"turn1_search:{q}"
            elif row["target_tool"] == "manage_cart":
                if "cart_add" in tags or "missing_variants" in tags:
                    q = _preseed_turn1_search(base_url, sid, row)
                    if q:
                        preseed_note = f"turn1_search:{q}"
                elif "cart_update" in tags or "cart_remove" in tags or "missing_update_field" in tags:
                    brand, db_cat, _ = _extract_brand_and_category(row["tts_text"])
                    prod = _fetch_matching_product(base_url, brand=brand, category=db_cat, cache=product_cache)
                    if prod:
                        _preseed_cart_for_session(base_url, sid, prod)
                        preseed_note = f"cart:{prod['product_id']}"
                elif "cart_view" in tags and seed_prod:
                    _preseed_cart_for_session(base_url, sid, seed_prod)
                    preseed_note = f"cart:{seed_prod['product_id']}"

        wav_path = PROJECT_ROOT / row["audio_path"]
        wav_bytes = wav_path.read_bytes()

        t0 = time.perf_counter()
        http_status = 0
        resp_json: Dict[str, Any] = {}
        err_msg: Optional[str] = None
        for attempt in range(2):
            try:
                r = requests.post(
                    f"{base_url}/api/agent/voice",
                    headers={"X-Session-Id": sid},
                    data={"session_id": sid},
                    files={"audio": (wav_path.name, wav_bytes, "audio/wav")},
                    timeout=60,
                )
                http_status = r.status_code
                if http_status == 200:
                    resp_json = r.json()
                    err_msg = None
                    break
                err_msg = f"HTTP {http_status}: {r.text[:150]}"
            except Exception as exc:
                err_msg = str(exc)
            time.sleep(0.5)

        wall_ms = int((time.perf_counter() - t0) * 1000)
        if err_msg is not None:
            passed = False
            reason = f"http_error: {err_msg}"
            turn_status = "http_error"
            reply_text = ""
            asr_info = {}
            tools_called = []
            server_ms = wall_ms
            require_pin = False
        else:
            passed, reason = _evaluate_turn_outcome(row, resp_json)
            turn_status = str(resp_json.get("status") or "done")
            reply_text = str(resp_json.get("reply_text") or "")
            asr_info = resp_json.get("asr_info") or {}
            tools_called = _extract_tools_called(resp_json.get("harness_logs") or [])
            server_ms = int(resp_json.get("total_latency_ms") or wall_ms)
            require_pin = bool(resp_json.get("require_pin"))

        rec = {
            "id": row["id"],
            "target_tool": row["target_tool"],
            "noise_level": row["noise_level"],
            "tags": row.get("tags", []),
            "preseed": preseed_note,
            "tts_text": row["tts_text"],
            "asr_normalized": asr_info.get("normalized_text", ""),
            "avg_logprob": asr_info.get("avg_logprob"),
            "asr_latency_ms": asr_info.get("latency_ms", 0),
            "server_latency_ms": server_ms,
            "wall_latency_ms": wall_ms,
            "http_status": http_status,
            "status": turn_status,
            "require_pin": require_pin,
            "tools_called": tools_called,
            "reply_text": reply_text,
            "passed": passed,
            "reason": reason,
        }
        results.append(rec)
        by_tool[row["target_tool"]].append(rec)
        by_noise[row["noise_level"]].append(rec)
        status_counter[turn_status] += 1
        reason_counter[reason] += 1

        if idx % 20 == 0 or idx == len(rows):
            ok_so_far = sum(1 for x in results if x["passed"])
            mean_srv = float(np.mean([x["server_latency_ms"] for x in results]))
            print(
                f"  -> Tiến độ {idx:3d}/{len(rows)} | Thành công: {ok_so_far}/{idx} ({ok_so_far/idx:.1%}) | "
                f"Server Latency TB: {mean_srv:.0f} ms",
                flush=True,
            )

    total_n = len(results)
    passed_n = sum(1 for x in results if x["passed"])
    failed_n = total_n - passed_n
    http_ok_n = sum(1 for x in results if x["http_status"] == 200)

    # Checkout PIN handoff metric
    checkout_rows = [x for x in results if "checkout" in set(x["tags"]) and "missing_info" not in set(x["tags"])]
    pin_ok_n = sum(1 for x in checkout_rows if x["require_pin"])

    # Missing info clarify metric
    missing_rows = [x for x in results if "missing_info" in set(x["tags"])]
    missing_ok_n = sum(1 for x in missing_rows if x["passed"])

    srv_lats = [x["server_latency_ms"] for x in results if x["http_status"] == 200]
    asr_lats = [x["asr_latency_ms"] for x in results if x["http_status"] == 200 and x["asr_latency_ms"]]

    summary = {
        "base_url": base_url,
        "eval_mode": eval_mode,
        "total_samples": total_n,
        "http_200_count": http_ok_n,
        "passed_count": passed_n,
        "failed_count": failed_n,
        "pass_rate": round(passed_n / max(1, total_n), 4),
        "fail_rate": round(failed_n / max(1, total_n), 4),
        "checkout_pin_handoff": {
            "total": len(checkout_rows),
            "pin_triggered": pin_ok_n,
            "rate": round(pin_ok_n / max(1, len(checkout_rows)), 4),
        },
        "missing_info_handling": {
            "total": len(missing_rows),
            "passed": missing_ok_n,
            "rate": round(missing_ok_n / max(1, len(missing_rows)), 4),
        },
        "status_distribution": dict(status_counter),
        "server_latency_ms": {
            "min": int(np.min(srv_lats)) if srv_lats else 0,
            "p50": int(np.percentile(srv_lats, 50)) if srv_lats else 0,
            "mean": round(float(np.mean(srv_lats)), 1) if srv_lats else 0.0,
            "p90": int(np.percentile(srv_lats, 90)) if srv_lats else 0,
            "max": int(np.max(srv_lats)) if srv_lats else 0,
        },
        "asr_latency_ms_mean": round(float(np.mean(asr_lats)), 1) if asr_lats else 0.0,
        "by_tool": {
            k: {
                "total": len(v),
                "passed": sum(1 for x in v if x["passed"]),
                "failed": sum(1 for x in v if not x["passed"]),
                "pass_rate": round(sum(1 for x in v if x["passed"]) / len(v), 4),
            }
            for k, v in by_tool.items()
        },
        "by_noise": {
            k: {
                "total": len(v),
                "passed": sum(1 for x in v if x["passed"]),
                "failed": sum(1 for x in v if not x["passed"]),
                "pass_rate": round(sum(1 for x in v if x["passed"]) / len(v), 4),
            }
            for k, v in by_noise.items()
        },
        "elapsed_total_sec": round(time.perf_counter() - t_start_all, 1),
    }

    failed_samples = [x for x in results if not x["passed"]]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({"summary": summary, "failed_samples": failed_samples, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n================ BÁO CÁO NGHIỆM THU E2E 200 MẪU ================")
    print(f"Tổng mẫu chạy        : {total_n} (HTTP 200: {http_ok_n}/{total_n})")
    print(f"Tỷ lệ THÀNH CÔNG     : {passed_n}/{total_n} ({summary['pass_rate']:.2%})")
    print(f"Tỷ lệ THẤT BẠI       : {failed_n}/{total_n} ({summary['fail_rate']:.2%})")
    print(f"Chặn PIN Checkout    : {pin_ok_n}/{len(checkout_rows)} ({summary['checkout_pin_handoff']['rate']:.2%})")
    print(f"Xử lý thiếu thông tin: {missing_ok_n}/{len(missing_rows)} ({summary['missing_info_handling']['rate']:.2%})")
    print(f"Phân bố status       : {dict(status_counter)}")
    sl = summary["server_latency_ms"]
    print(f"Độ trễ Server (ms)   : min={sl['min']} | P50={sl['p50']} | mean={sl['mean']} | P90={sl['p90']} | max={sl['max']} (ASR TB: {summary['asr_latency_ms_mean']} ms)")
    print("\n--- Theo nhóm Tool ---")
    for k, st in summary["by_tool"].items():
        print(f"  {k:20s}: {st['passed']:2d}/{st['total']:2d} ({st['pass_rate']:.1%}) | fail={st['failed']}")
    print("\n--- Theo mức nhiễu ---")
    for k, st in summary["by_noise"].items():
        print(f"  {k:8s}: {st['passed']:3d}/{st['total']:3d} ({st['pass_rate']:.1%}) | fail={st['failed']}")
    print(f"\nĐã lưu báo cáo chi tiết tại: {report_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy nghiệm thu E2E 200 file WAV qua /api/agent/voice")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="URL gốc của server.py")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--single-turn",
        action="store_true",
        help="Chạy đánh giá đơn lượt (không nạp sẵn Lượt 1 tìm kiếm/giỏ hàng như Vòng 1)",
    )
    args = parser.parse_args()
    run_eval(
        args.base_url,
        Path(args.manifest),
        Path(args.report),
        limit=args.limit,
        multi_turn=not args.single_turn,
    )


if __name__ == "__main__":
    main()
