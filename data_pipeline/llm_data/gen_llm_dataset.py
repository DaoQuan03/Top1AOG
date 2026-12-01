"""Sinh dataset bằng Teacher API, không dùng các câu mẫu tự bịa để thay cho train thật."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.llm.client import LLMClient, parse_output
from ai_service.harness.guardrail import Guardrail
from ai_service.llm.prompt_loader import load_tools, load_yaml, render_prompt, resolve_path
from shared.schemas import CatalogSummary, SessionState, TOOL_ARGS_SCHEMA_MAP, ToolCallPayload


def load_config(path=None):
    return load_yaml(path or os.getenv("PIPELINE_CONFIG_PATH", "data_pipeline/llm_data/pipeline_config.yaml"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def catalog_issues(catalog, config):
    issues = []
    for product in catalog.sample_products:
        name = product["name"].casefold()
        for field, mapping in (("category", "category_name_markers"), ("brand", "brand_name_markers")):
            markers = config["dataset"][mapping].get(product[field], [])
            if markers and not any(marker.casefold() in name for marker in markers):
                issues.append({"product_id": product["product_id"], "field": field,
                               "label": product[field], "name": product["name"]})
    return issues


def validate_call(call):
    schema = TOOL_ARGS_SCHEMA_MAP[call.name]
    if set(call.arguments) - set(schema.model_fields):
        raise ValueError("Tool có trường không được khai báo.")
    return schema.model_validate(call.arguments, strict=True).model_dump(exclude_none=True)


def validate_sample(row, catalog):
    """Chỉ kiểm tra đáp án đúng; bad_output của ca sửa lỗi được giữ nguyên làm đầu vào."""
    if not isinstance(row.get("scenario_id"), str) or not row["scenario_id"].strip():
        raise ValueError("Thiếu scenario_id để chia tập theo nhóm.")
    messages = row["messages"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Hội thoại phải kết thúc bằng đáp án assistant.")
    if messages[0]["role"] != "user":
        raise ValueError("messages không chứa system prompt; bắt đầu bằng user.")
    for message in messages:
        if set(message) != {"role", "content"} or message["role"] not in ("user", "assistant"):
            raise ValueError("Sai định dạng role/content.")
        if not isinstance(message["content"], str) or not message["content"].strip():
            raise ValueError("content phải là chuỗi không rỗng.")
    state = SessionState.model_validate({"session_id": "dataset", **row.get("session_state", {})})
    if state.history:
        raise ValueError("Lịch sử phải nằm trong messages, không lặp vào session_state.")
    expected = row["expected"]
    if expected["guardrail"] not in ("EXECUTE", "CLARIFY", "CONFIRM_PIN", "CONFIRM_CANCEL"):
        raise ValueError("Nhãn guardrail không hợp lệ.")
    output = parse_output(messages[-1]["content"])
    target = expected.get("tool_call")
    products = {p["product_id"]: p for p in catalog.sample_products}
    vouchers = {v.code for v in catalog.vouchers}
    for item in [*state.last_viewed_products, *state.cart.items]:
        if item.product_id not in products:
            raise ValueError("State chứa ID ngoài catalog mẫu.")
        original = products[item.product_id]
        if item.name != original["name"] or item.brand != original["brand"]:
            raise ValueError("Tên/hãng trong state không khớp catalog.")
        item_price = getattr(item, "unit_price", getattr(item, "price", None))
        if item_price != original["price"]:
            raise ValueError("Giá trong state không khớp catalog.")
        if hasattr(item, "selected_variants"):
            if item.subtotal != item.unit_price * item.quantity:
                raise ValueError("Subtotal trong cart sai.")
            for key, value in item.selected_variants.items():
                if value not in original["variants"].get(key, []):
                    raise ValueError("Biến thể trong cart không có thật.")
    if isinstance(output, ToolCallPayload):
        if target is None:
            raise ValueError("Nhãn nói không gọi tool nhưng đáp án có tool.")
        target = ToolCallPayload.model_validate(target)
        args = validate_call(output)
        if output.name != target.name or args != validate_call(target):
            raise ValueError("Đáp án và expected.tool_call khác nhau.")
        product_id = args.get("product_id")
        if product_id and product_id not in products:
            raise ValueError("Đáp án bịa product_id.")
        if product_id:
            variants = products[product_id]["variants"]
            for key, value in args.get("variants", {}).items():
                if key not in variants or value not in variants[key]:
                    raise ValueError("Đáp án bịa biến thể.")
        if args.get("brand") and args["brand"] not in catalog.brands:
            raise ValueError("Đáp án bịa hãng.")
        if args.get("category") and args["category"] not in catalog.categories:
            raise ValueError("Đáp án bịa danh mục.")
        if args.get("voucher_code") and args["voucher_code"] not in vouchers:
            raise ValueError("Đáp án bịa voucher.")
        if output.name in ("apply_vouchers", "prepare_checkout") and not state.cart.items:
            raise ValueError("Đáp án thao tác trên giỏ rỗng.")
        if output.name == "manage_cart" and args["action"] in ("update", "remove"):
            if product_id not in {p.product_id for p in state.cart.items}:
                raise ValueError("Không thể sửa/xóa sản phẩm không có trong giỏ.")
        if output.name == "manage_orders" and args["action"] in ("status", "cancel"):
            context = " ".join(m["content"] for m in messages[:-1])
            if args["order_id"] not in context:
                raise ValueError("order_id không có trong ngữ cảnh trước đáp án.")
        if output.name == "prepare_checkout" and expected["guardrail"] != "CONFIRM_PIN":
            raise ValueError("Checkout phải có nhãn CONFIRM_PIN.")
        if output.name == "manage_orders" and args["action"] == "cancel":
            if expected["guardrail"] != "CONFIRM_CANCEL":
                raise ValueError("Hủy đơn phải có nhãn CONFIRM_CANCEL.")
        product = SimpleNamespace(variants=products[product_id]["variants"]) if product_id else None
        decision = Guardrail().check(ToolCallPayload(name=output.name, arguments=args), state, product)
        if decision.decision.value != expected["guardrail"]:
            raise ValueError("Nhãn guardrail không khớp trạng thái/thông tin đang thiếu.")
        slots = expected.get("slots", {})
        if not isinstance(slots, dict) or any(args.get(k) != v for k, v in slots.items()):
            raise ValueError("Nhãn slots không khớp đáp án.")
    elif target is not None:
        raise ValueError("Đáp án văn bản không khớp nhãn tool.")
    correction = expected.get("correction")
    if correction:
        if not isinstance(correction.get("bad_output"), str) or not isinstance(correction.get("feedback"), dict):
            raise ValueError("Ca tự sửa thiếu bad_output/feedback.")
        if len(messages) < 4 or messages[-3] != {"role": "assistant", "content": correction["bad_output"]}:
            raise ValueError("Hội thoại tự sửa thiếu lần gọi sai trước đó.")
        if messages[-2]["role"] != "user":
            raise ValueError("Thiếu phản hồi kiểm tra trước đáp án sửa lỗi.")
    row = dict(row)
    row["session_state"] = state.model_dump(mode="json")
    row["id"] = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return row


def training_messages(row, tools):
    state = SessionState.model_validate(row["session_state"])
    state_data = state.model_dump(mode="json", exclude={"history"})
    return [{"role": "system", "content": render_prompt("agent_system", tools=tools, state=state_data)},
            *row["messages"]]


def user_tokens(row):
    messages = row["messages"]
    if row.get("expected", {}).get("correction"):
        # Không để đoạn feedback cố định lấn át phép so sánh câu người dùng.
        messages = messages[:-2]
    text = " ".join(m["content"] for m in messages if m["role"] == "user")
    return set(text.casefold().split())


def near_duplicate(row, previous, threshold):
    tokens = user_tokens(row)
    return any(len(tokens & other) / max(1, len(tokens | other)) >= threshold for other in previous)


def split_samples(rows, config):
    """Không để cùng scenario_id ở cả train/val; không cắt hội thoại thành các lượt rời."""
    groups = {}
    for row in rows:
        groups.setdefault(row["scenario_id"], []).append(row)
    buckets = {}
    for group in groups.values():
        buckets.setdefault(group[0].get("scenario", "all"), []).append(group)
    rng = random.Random(config["seed"])
    validation, train = [], []
    for grouped in buckets.values():
        rng.shuffle(grouped)
        desired = math.ceil(sum(map(len, grouped)) * config["dataset"]["validation_fraction"])
        count = 0
        # Chọn cả nhóm nhưng tránh lấy dư thêm một nhóm lớn chỉ vì thiếu vài mẫu.
        while grouped:
            best = min(grouped, key=lambda group: abs(count + len(group) - desired))
            if count and abs(count + len(best) - desired) >= abs(count - desired):
                break
            grouped.remove(best)
            validation.extend(best)
            count += len(best)
        for group in grouped:
            train.extend(group)
    if len(validation) < config["dataset"]["min_validation_samples"] or not train:
        raise ValueError("Không đủ nhóm validation; tăng số mẫu/nhóm độc lập.")
    return train, validation


async def generate(config, *, dry_run=False):
    catalog = CatalogSummary.model_validate_json(resolve_path(config["catalog_path"]).read_text(encoding="utf-8"))
    issues = catalog_issues(catalog, config)
    report_dir = resolve_path(config["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {"catalog_samples": len(catalog.sample_products), "catalog_reviewed": config["dataset"]["catalog_reviewed"],
              "catalog_suspicions": issues, "mode": "dry_run" if dry_run else "generate"}
    (report_dir / "catalog_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if dry_run:
        # Không gọi API, không tạo train/val giả, không được xem là đạt quality gate.
        return report
    if not config["dataset"]["catalog_reviewed"]:
        raise ValueError("Catalog chưa được B duyệt. Xem reports/catalog_review.json trước khi sinh dữ liệu thật.")
    target = config["dataset"]["target_samples"]
    if not 500 <= target <= 2000:
        raise ValueError("target_samples phải trong khoảng 500–2000.")
    if math.ceil(target * config["dataset"]["validation_fraction"]) < config["dataset"]["min_validation_samples"]:
        raise ValueError("Tỷ lệ validation chưa đủ số mẫu tối thiểu.")
    tools = load_tools()
    teacher_prompt = load_yaml("configs/prompts/teacher_datagen.yaml")["system"]
    scenarios = config["dataset"]["scenarios"]
    if not math.isclose(sum(scenarios.values()), 1.0):
        raise ValueError("Tổng tỷ lệ scenarios phải bằng 1.")
    quotas = {name: math.floor(target * weight) for name, weight in scenarios.items()}
    quotas[next(iter(quotas))] += target - sum(quotas.values())
    rows, tokens, rejected, counts = [], [], [], Counter()
    teacher = LLMClient(teacher=True)
    try:
        for batch in range(config["dataset"]["max_teacher_batches"]):
            remaining = [name for name in quotas if counts[name] < quotas[name]]
            if not remaining:
                break
            scenario = max(remaining, key=lambda name: quotas[name] - counts[name])
            count = min(config["dataset"]["batch_size"], quotas[scenario] - counts[scenario])
            prompt = render_prompt("teacher_datagen", count=count, scenario=scenario, prefix=f"{scenario}_{batch}",
                                   tools=tools, state_schema=SessionState.model_json_schema(), catalog=catalog.model_dump())
            raw = await teacher.complete([{"role": "system", "content": teacher_prompt}, {"role": "user", "content": prompt}],
                                         max_tokens=config["dataset"]["teacher_max_tokens"],
                                         temperature=config["dataset"]["teacher_temperature"])
            try:
                payload = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
                candidates = payload["samples"]
                if not isinstance(candidates, list):
                    raise ValueError("samples không phải list")
            except (ValueError, KeyError, TypeError) as exc:
                rejected.append({"batch": batch, "reason": str(exc)})
                continue
            for candidate in candidates[:count]:
                try:
                    candidate = validate_sample(candidate, catalog)
                    if near_duplicate(candidate, tokens, config["dataset"]["near_duplicate_threshold"]):
                        raise ValueError("Hội thoại trùng/gần trùng.")
                    expected_tool = candidate["expected"].get("tool_call")
                    if scenario in TOOL_ARGS_SCHEMA_MAP and (not expected_tool or expected_tool["name"] != scenario):
                        raise ValueError("Không đúng quota tool đang yêu cầu.")
                    if scenario == "self_correction" and not candidate["expected"].get("correction"):
                        raise ValueError("Quota tự sửa phải có correction.")
                    if scenario == "clarification" and candidate["expected"]["guardrail"] != "CLARIFY":
                        raise ValueError("Quota hỏi lại phải có nhãn CLARIFY.")
                    candidate["scenario"] = scenario
                    rows.append(candidate)
                    tokens.append(user_tokens(candidate))
                    counts[scenario] += 1
                except (ValueError, KeyError, TypeError) as exc:
                    rejected.append({"batch": batch, "reason": str(exc)})
            write_jsonl(report_dir / "accepted_partial.jsonl", rows)
            print(f"batch={batch + 1} accepted={len(rows)}/{target} rejected={len(rejected)}", flush=True)
    finally:
        await teacher.close()
        write_jsonl(report_dir / "rejected.jsonl", rejected)
    if len(rows) != target:
        raise ValueError("Chưa đạt quota dataset; xem accepted_partial.jsonl và rejected.jsonl. Chưa xuất tập train/val.")
    train, validation = split_samples(rows, config)
    directory = resolve_path(config["dataset_dir"])
    write_jsonl(directory / "train.jsonl", train)
    write_jsonl(directory / "val.jsonl", validation)
    report.update(train=len(train), validation=len(validation), scenario_counts=dict(counts), rejected=len(rejected))
    for name in ("train", "val"):
        report[f"{name}_sha256"] = hashlib.sha256((directory / f"{name}.jsonl").read_bytes()).hexdigest()
    (report_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(generate(load_config(args.config), dry_run=args.dry_run)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
