"""Kiểm tra notebook hậu huấn luyện độc lập (export + eval độc lập + smoke test)."""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat

from data_pipeline.llm_data.build_posttrain_notebook import BUNDLE_PATHS, ROOT
from data_pipeline.llm_data.gen_independent_val import generate_independent_validation
from data_pipeline.llm_data.gen_llm_dataset import load_config, read_jsonl, validate_sample
from shared.schemas import CatalogSummary

NOTEBOOK = ROOT / "data_pipeline/llm_data/export_eval_deploy_colab.ipynb"


def test_posttrain_notebook_bundle_and_defaults():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    meta = notebook.metadata["voice_shopping"]
    assert meta["standalone"] is True
    assert meta["stage"] == "posttrain"
    hashes = meta["bundle_sha256"]
    assert set(hashes) == set(BUNDLE_PATHS)
    for name, digest in hashes.items():
        source = (ROOT / name).read_text(encoding="utf-8")
        assert hashlib.sha256(source.encode()).hexdigest() == digest, f"Chạy lại build_posttrain_notebook: {name}"
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"posttrain-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            assert cell.execution_count is None and not cell.outputs

    config_cell = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
    defaults = {}
    exec(config_cell, defaults)
    assert defaults["DRY_RUN"] is False
    assert defaults["EXPORT_MERGED"] is True
    assert defaults["EXPORT_GGUF"] is True
    assert defaults["SERVE_BACKEND"] == "ollama"
    assert defaults["RUN_EVAL_LIMIT"] == 0
    assert defaults["RUN_AI_SERVICE_SMOKE_TEST"] is True


def test_independent_validation_covers_all_requirements(tmp_path):
    cfg = load_config()
    out = tmp_path / "val_independent.jsonl"
    meta = generate_independent_validation(cfg, output_path=out, train_path=None)
    assert meta["sample_count"] >= 100
    assert meta["data_origin"] == "handcrafted_independent"
    rows = read_jsonl(out)
    catalog = CatalogSummary.model_validate_json((ROOT / "data_pipeline/catalog_summary.json").read_text(encoding="utf-8"))
    for row in rows:
        validate_sample(row, catalog)
        assert row["data_origin"] != "synthetic_templates"
    tools = {(r["expected"].get("tool_call") or {}).get("name") for r in rows}
    assert {
        "search_products", "get_product_info", "manage_cart",
        "apply_vouchers", "prepare_checkout", "manage_orders",
    }.issubset(tools)
    guards = {r["expected"]["guardrail"] for r in rows}
    assert {"EXECUTE", "CLARIFY", "CONFIRM_PIN", "CONFIRM_CANCEL"}.issubset(guards)
    assert sum(1 for r in rows if r["expected"].get("correction")) >= 10


def test_posttrain_notebook_standalone_dry_run(tmp_path):
    workspace = tmp_path / "standalone_posttrain"
    runner = '''
import ast, asyncio, inspect, json, sys
from pathlib import Path
notebook = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
scope = {"__name__": "__posttrain_smoke__"}
async def main():
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compiled = compile(source, f"posttrain-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(compiled, scope)
        if inspect.isawaitable(result):
            await result
        if index == 1:
            scope.update(DRY_RUN=True, USE_DRIVE=False)
    assert scope["DRY_RUN"] is True
    assert scope["VAL_INDEPENDENT_PATH"].exists()
    assert scope["val_meta"]["sample_count"] >= 100
    assert (scope["RUN_DIR"] / "deploy_kit.zip").exists()
    modelfile = scope["MODELFILE_TEMPLATE"].replace("__GGUF_NAME__", "m.gguf").replace("__MAX_SEQ__", "4096")
    assert "{{ .System }}" in modelfile and "{{ .Role }}" in modelfile and "{{ .Content }}" in modelfile
    compile(scope["MOCK_STORE_SCRIPT"].format(catalog_path="catalog.json"), "mock_store", "exec")
    print("POSTTRAIN_STANDALONE_OK")
asyncio.run(main())
'''
    env = dict(os.environ, VOICE_POSTTRAIN_WORKSPACE=str(workspace), PYTHONPATH="")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", runner, str(NOTEBOOK)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "POSTTRAIN_STANDALONE_OK" in result.stdout


def test_all_in_one_notebook_bundle_and_standalone_dry_run(tmp_path):
    from data_pipeline.llm_data.build_all_in_one_notebook import BUNDLE_PATHS as ALL_PATHS

    all_nb_path = ROOT / "data_pipeline/llm_data/voice_shopping_all_in_one_colab.ipynb"
    notebook = nbformat.read(all_nb_path, as_version=4)
    nbformat.validate(notebook)
    meta = notebook.metadata["voice_shopping"]
    assert meta["standalone"] is True and meta["stage"] == "all_in_one"
    hashes = meta["bundle_sha256"]
    assert set(hashes) == set(ALL_PATHS)
    for name, digest in hashes.items():
        source = (ROOT / name).read_text(encoding="utf-8")
        assert hashlib.sha256(source.encode()).hexdigest() == digest, f"Chạy lại build_all_in_one_notebook: {name}"

    defaults = {}
    exec(next(c.source for c in notebook.cells if c.cell_type == "code"), defaults)
    assert defaults["RUN_NAME"] == "shopping-v2"
    assert defaults["TARGET_SAMPLES"] == 1800
    assert defaults["EXPORT_MERGED"] is True and defaults["EXPORT_GGUF"] is True
    assert defaults["SKIP_TRAIN_IF_ADAPTER_EXISTS"] is True

    workspace = tmp_path / "standalone_allinone"
    runner = '''
import ast, asyncio, inspect, json, sys
from pathlib import Path
notebook = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
scope = {"__name__": "__allinone_smoke__"}
async def main():
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compiled = compile(source, f"allinone-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(compiled, scope)
        if inspect.isawaitable(result):
            await result
        if index == 1:
            scope.update(DRY_RUN=True, USE_DRIVE=False)
    assert scope["VAL_INDEPENDENT_PATH"].exists()
    assert scope["val_meta"]["sample_count"] >= 100
    assert (scope["RUN_DIR"] / "deploy_kit.zip").exists()
    modelfile = scope["MODELFILE_TEMPLATE"].replace("__GGUF_NAME__", "m.gguf").replace("__MAX_SEQ__", "4096")
    assert "{{ .System }}" in modelfile and "{{ .Role }}" in modelfile
    compile(scope["MOCK_STORE_SCRIPT"].format(catalog_path="catalog.json"), "mock_store", "exec")
    print("ALLINONE_STANDALONE_OK")
asyncio.run(main())
'''
    env = dict(os.environ, VOICE_ALLINONE_WORKSPACE=str(workspace), PYTHONPATH="")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", runner, str(all_nb_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALLINONE_STANDALONE_OK" in result.stdout
