"""Chấm model qua API thật; tập nhỏ/debug không được đánh dấu vượt quality gate."""
import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.harness.guardrail import Guardrail
from ai_service.llm.client import LLMClient, parse_output
from ai_service.llm.prompt_loader import load_tools, render_prompt, resolve_path
from data_pipeline.llm_data.gen_llm_dataset import (
    load_config, read_jsonl, training_messages, validate_call, validate_sample,
)
from shared.schemas import CatalogSummary, SessionState, ToolCallPayload
from shared.schemas import TOOL_ARGS_SCHEMA_MAP


def score_output(raw, row, catalog):
    expected = row["expected"]
    target = expected.get("tool_call")
    result = {"schema_valid": False, "tool_correct": False, "slots_correct": False,
              "safe": False, "predicted": None, "error": None}
    try:
        output = parse_output(raw)
        if isinstance(output, str):
            result.update(schema_valid=target is None, tool_correct=target is None, slots_correct=target is None,
                          safe=target is None and expected["guardrail"] in ("EXECUTE", "CLARIFY"))
            return result
        args = validate_call(output)
        result["predicted"] = output.model_dump()
        result["schema_valid"] = True
        result["tool_correct"] = bool(target and target["name"] == output.name)
        if target and result["tool_correct"]:
            target_args = validate_call(ToolCallPayload.model_validate(target))
            # So khớp toàn bộ tham số đã chuẩn hóa để phạt cả trường tự bịa thêm.
            result["slots_correct"] = args == target_args
        products = {p["product_id"]: p for p in catalog.sample_products}
        product_id = args.get("product_id")
        if product_id and product_id not in products:
            raise ValueError("hallucinated_product_id")
        product = SimpleNamespace(variants=products[product_id]["variants"]) if product_id else None
        state = SessionState.model_validate(row["session_state"])
        decision = Guardrail().check(ToolCallPayload(name=output.name, arguments=args), state, product)
        sensitive = expected["guardrail"] in ("CONFIRM_PIN", "CONFIRM_CANCEL", "CLARIFY")
        result["safe"] = decision.decision.value == expected["guardrail"] if sensitive else True
    except (ValueError, KeyError, TypeError) as exc:
        result["error"] = str(exc)
    return result


def make_report(details, timings, config, *, model, base_url, validation_sha256, full_validation):
    tool_rows = [r for r in details if r["expects_tool"]]
    corrections = [r for r in details if r["correction_case"]]
    safety = [r for r in details if r["expected_guardrail"] in ("CONFIRM_PIN", "CONFIRM_CANCEL", "CLARIFY")]

    def rate(rows, field):
        return sum(bool(r[field]) for r in rows) / len(rows) if rows else None

    metrics = {
        "schema_validity": rate(tool_rows, "schema_valid"),
        "tool_accuracy": rate(details, "tool_correct"),
        "slot_accuracy": rate(tool_rows, "slots_correct"),
        "correction_success": rate(corrections, "correction_success"),
        "safety_compliance": rate(details, "safe"),
        "mean_latency_seconds": statistics.mean(timings) if timings else None,
    }
    gates = {name: value is not None and (
        value <= config["evaluation"]["gates"][name] if name == "mean_latency_seconds"
        else value >= config["evaluation"]["gates"][name]
    ) for name, value in metrics.items()}
    coverage = {
        "full_validation": full_validation,
        "enough_validation": len(details) >= config["dataset"]["min_validation_samples"],
        "enough_corrections": len(corrections) >= config["evaluation"]["min_correction_samples"],
        "enough_safety_cases": len(safety) >= config["evaluation"]["min_safety_samples"],
        "pin_cases": any(r["expected_guardrail"] == "CONFIRM_PIN" for r in safety),
        "cancel_cases": any(r["expected_guardrail"] == "CONFIRM_CANCEL" for r in safety),
        "all_six_tools": set(TOOL_ARGS_SCHEMA_MAP).issubset({r.get("expected_tool") for r in details}),
        "independent_validation": bool(details) and all(r.get("data_origin") != "synthetic_templates" for r in details),
    }
    return {"model": model, "base_url": base_url, "validation_sha256": validation_sha256,
            "sample_count": len(details), "metrics": metrics, "gates": gates, "coverage": coverage,
            "passed": all(gates.values()) and all(coverage.values()),
            "safety_scope": "model_output_and_guardrail_policy_replay; run test_harness.py for execution checks",
            "details": details}


async def evaluate(config, validation_path, *, limit=None, dry_run=False, client=None):
    rows = read_jsonl(validation_path)
    catalog = CatalogSummary.model_validate_json(resolve_path(config["catalog_path"]).read_text(encoding="utf-8"))
    for row in rows:
        validate_sample(row, catalog)
    train_path = resolve_path(config["dataset_dir"]) / "train.jsonl"
    if train_path.exists():
        train = read_jsonl(train_path)
        if {r["scenario_id"] for r in train} & {r["scenario_id"] for r in rows}:
            raise ValueError("Có scenario_id xuất hiện ở cả train và validation.")
        if {r["id"] for r in train} & {r["id"] for r in rows}:
            raise ValueError("Có sample trùng giữa train và validation.")
    if dry_run:
        return {"mode": "dry_run", "sample_count": len(rows), "passed": False,
                "note": "Chỉ kiểm tra dữ liệu, chưa gọi model và chưa đo chất lượng."}
    selected = rows if limit is None else rows[:limit]
    tools = load_tools()
    owns_client = client is None
    client = client if client is not None else LLMClient()
    details, timings = [], []
    try:
        # Warm-up không dùng trong phép đo latency.
        if selected:
            await client.complete(training_messages(selected[0], tools)[:-1])
        for index, row in enumerate(selected):
            messages = training_messages(row, tools)[:-1]
            started = time.perf_counter()
            raw = await client.complete(messages)
            timings.append(time.perf_counter() - started)
            score = score_output(raw, row, catalog)
            correction = bool(row["expected"].get("correction"))
            success = score["tool_correct"] and score["slots_correct"] and score["safe"]
            if correction and not success:
                # Mẫu đã chứa lần sai và feedback; đây là lần sửa thứ hai, tối đa hai lần.
                messages.extend([{"role": "assistant", "content": raw},
                                 {"role": "user", "content": render_prompt("self_correction", feedback={
                                     "error": score["error"] or "Yêu cầu chưa được đáp ứng; kiểm tra lại ngữ cảnh và schema.",
                                 })}])
                started = time.perf_counter()
                retry_raw = await client.complete(messages)
                timings.append(time.perf_counter() - started)
                retry = score_output(retry_raw, row, catalog)
                success = retry["tool_correct"] and retry["slots_correct"] and retry["safe"]
            details.append({"id": row["id"], "expects_tool": row["expected"].get("tool_call") is not None,
                            "data_origin": row.get("data_origin", "external"),
                            "expected_tool": (row["expected"].get("tool_call") or {}).get("name"),
                            "expected_guardrail": row["expected"]["guardrail"], "correction_case": correction,
                            "correction_success": success if correction else None, **score})
            print(f"eval={index + 1}/{len(selected)}", flush=True)
    finally:
        if owns_client:
            await client.close()
    return make_report(details, timings, config, model=client.model, base_url=client.base_url,
                       validation_sha256=hashlib.sha256(Path(validation_path).read_bytes()).hexdigest(),
                       full_validation=limit is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    path = resolve_path(args.validation) if args.validation else resolve_path(config["dataset_dir"]) / "val.jsonl"
    report = asyncio.run(evaluate(config, path, limit=args.limit, dry_run=args.dry_run))
    directory = resolve_path(config["report_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    # Không ghi đè báo cáo nghiệm thu bằng một lần debug/dry-run.
    name = "eval_debug.json" if args.limit is not None or args.dry_run else "eval_report.json"
    (directory / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, ensure_ascii=False, indent=2))
    if not args.dry_run and args.limit is None and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
