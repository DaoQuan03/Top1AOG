"""Kiểm tra nguồn đọc, nhãn tổng hợp và các ràng buộc của bộ sinh không API."""
import hashlib
import random
from pathlib import Path

import pytest

from ai_service.harness.test_harness import catalog
from data_pipeline.llm_data.eval_llm import make_report
from data_pipeline.llm_data.gen_llm_dataset import load_config, split_samples, validate_sample
from data_pipeline.llm_data.gen_mock_dataset import candidate, generate_mock_dataset, load_mock_catalog
from shared.schemas import TOOL_ARGS_SCHEMA_MAP, VoucherInfo


@pytest.mark.parametrize("scenario", [*TOOL_ARGS_SCHEMA_MAP, "clarification", "self_correction", "conversation"])
def test_mock_targets_match_schema_and_guardrail(scenario):
    source = catalog()
    source.vouchers = [VoucherInfo(code="MOCK10", description="Mock voucher", discount_type="fixed", discount_value=10000)]
    for seed in range(6):
        row = validate_sample(candidate(scenario, "request", source, random.Random(seed)), source)
        assert row["data_origin"] == "synthetic_templates"
        assert row["scenario"] == scenario


def test_reading_sqlite_does_not_change_original_database():
    path = Path(__file__).resolve().parents[2] / "store_backend/mock_store.db"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    source = load_mock_catalog("unused", database_path=path)
    assert source.sample_products and source.vouchers
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_existing_external_dataset_is_not_overwritten(tmp_path):
    cfg = load_config()
    cfg["dataset_dir"] = str(tmp_path)
    path = tmp_path / "train.jsonl"
    path.write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(ValueError, match="ghi đè"):
        generate_mock_dataset(cfg)
    assert path.read_text(encoding="utf-8") == "do not overwrite"


def test_perfect_template_scores_do_not_certify_real_quality_gate():
    names = list(TOOL_ARGS_SCHEMA_MAP)
    rows = [{"expects_tool": True, "expected_tool": names[i % len(names)],
             "expected_guardrail": "CONFIRM_PIN" if i % 2 else "CONFIRM_CANCEL",
             "correction_case": i < 20, "correction_success": True,
             "schema_valid": True, "tool_correct": True, "slots_correct": True, "safe": True,
             "data_origin": "synthetic_templates"} for i in range(150)]
    report = make_report(rows, [0.1] * 150, load_config(), model="mock", base_url="colab-local",
                         validation_sha256="test", full_validation=True)
    assert all(report["gates"].values())
    assert report["coverage"]["independent_validation"] is False
    assert report["passed"] is False


def test_split_does_not_take_large_extra_group_to_fill_small_gap():
    cfg = load_config()
    cfg["dataset"]["min_validation_samples"] = 1
    rows = [{"scenario_id": f"family-{i % 6}", "scenario": "search_products"} for i in range(200)]
    train, val = split_samples(rows, cfg)
    assert abs(len(val) / len(rows) - 0.15) < 0.03
    assert not {r["scenario_id"] for r in train} & {r["scenario_id"] for r in val}
