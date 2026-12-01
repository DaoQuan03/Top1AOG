"""Kiểm tra notebook độc lập, không có GPU, không gọi Teacher hay tải model."""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat

from data_pipeline.llm_data.build_colab_notebook import BUNDLE_PATHS, ROOT

NOTEBOOK = ROOT / "data_pipeline/llm_data/finetune_qwen.ipynb"


def test_notebook_bundle_is_current_and_has_no_saved_outputs():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    assert notebook.metadata["voice_shopping"]["standalone"] is True
    hashes = notebook.metadata["voice_shopping"]["bundle_sha256"]
    assert set(hashes) == set(BUNDLE_PATHS)
    for name, digest in hashes.items():
        source = (ROOT / name).read_text(encoding="utf-8")
        assert hashlib.sha256(source.encode()).hexdigest() == digest, f"Chạy lại builder: {name}"
    assert not any(name.endswith(".env") or name.endswith("train.jsonl") for name in hashes)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            assert cell.execution_count is None and not cell.outputs
    assert "495,42" in notebook.cells[0].source
    config_cell = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
    defaults = {}
    exec(config_cell, defaults)
    assert defaults["DRY_RUN"] is False and defaults["DEBUG"] is False
    assert defaults["DATA_SOURCE"] == "mock" and defaults["USE_DRIVE"] is True


def test_notebook_runs_in_empty_directory_without_repo(tmp_path):
    workspace = tmp_path / "standalone"
    runner = '''
import ast, asyncio, inspect, json, sys
from pathlib import Path
notebook = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
scope = {"__name__": "__standalone_smoke__"}
async def main():
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compiled = compile(source, f"notebook-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(compiled, scope)
        if inspect.isawaitable(result):
            await result
        if index == 1:
            # Chỉ smoke test offline dùng CPU; notebook giao người dùng mặc định train thật.
            scope.update(DRY_RUN=True, DEBUG=True, DATA_SOURCE="drive", USE_DRIVE=False)
    assert scope["DRY_RUN"] is True
    assert scope["DATA_READY"] is False
    assert "torch" not in scope
    helper_path = Path(sys.modules["ai_service.llm.prompt_loader"].__file__).resolve()
    assert helper_path.is_relative_to(scope["WORKSPACE"]), helper_path
    assert (scope["RUN_DIR"] / "preflight.json").exists()
    assert not (scope["RUN_DIR"] / "final_adapter").exists()
    assert not (scope["DATA_DIR"] / "train.jsonl").exists()
    print("STANDALONE_SMOKE_OK")
asyncio.run(main())
'''
    env = dict(os.environ, VOICE_COLAB_WORKSPACE=str(workspace), PYTHONPATH="")
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", runner, str(NOTEBOOK)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "STANDALONE_SMOKE_OK" in result.stdout


def test_evaluator_accepts_notebook_predictor_without_owning_it(tmp_path, monkeypatch):
    import asyncio
    from data_pipeline.llm_data import eval_llm
    from data_pipeline.llm_data.gen_llm_dataset import load_config, validate_sample, write_jsonl
    from ai_service.harness.test_harness import catalog, sample, tool

    source_catalog = catalog()
    path = tmp_path / "catalog_summary.json"
    path.write_text(source_catalog.model_dump_json(), encoding="utf-8")
    cfg = load_config()
    cfg["catalog_path"] = str(path)
    cfg["dataset_dir"] = str(tmp_path)
    row = validate_sample(sample(), source_catalog)
    validation = tmp_path / "val.jsonl"
    write_jsonl(validation, [row])

    class NotebookPredictor:
        model = "fake-notebook-model"
        base_url = "colab-local"
        calls = 0

        async def complete(self, messages):
            self.calls += 1
            return tool("search_products", brand="Nike")

    def no_http_client():
        raise AssertionError("Không được tạo API client trong chế độ notebook")

    monkeypatch.setattr(eval_llm, "LLMClient", no_http_client)
    predictor = NotebookPredictor()
    report = asyncio.run(eval_llm.evaluate(cfg, validation, limit=1, client=predictor))
    assert predictor.calls == 2  # Warm-up và một lần chấm.
    assert report["base_url"] == "colab-local"
    assert report["metrics"]["tool_accuracy"] == 1
    assert report["passed"] is False
