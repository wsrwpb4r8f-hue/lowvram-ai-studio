"""v3.0.0 参数矩阵测试（矩阵 / 上限 / 断点续跑 / 失败跳过 / 离线对比页）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from PIL import Image

from app.grid_matrix import (
    DIMENSIONS,
    MAX_CELLS_HARD,
    GridError,
    GridMatrixRunner,
    GridStore,
    build_matrix,
    cell_key,
    normalize_axes,
)


def axes_basic() -> dict:
    return {"model": ["realistic", "anime"], "steps": [8, 16], "cfg": [1, 3.5]}


def test_normalize_and_count():
    ax = normalize_axes(axes_basic())
    assert ax["model"] == ["realistic", "anime"] and ax["steps"] == [8, 16]
    assert "seed" not in ax
    m = build_matrix(axes_basic())
    assert m["count"] == 8
    assert len({c["key"] for c in m["cells"]}) == 8
    assert m["cells"][0]["label"].startswith("底模=")


def test_dedupe_and_numeric_casting():
    ax = normalize_axes({"steps": ["8", 8, "16"], "cfg": ["1.5", 1.5]})
    assert ax["steps"] == [8, 16] and ax["cfg"] == [1.5]


def test_requires_at_least_one_dimension():
    with pytest.raises(GridError):
        normalize_axes({})
    with pytest.raises(GridError):
        build_matrix({"model": [], "steps": []})


def test_safety_cap_blocks_oversize():
    axes = {"model": [f"m{i}" for i in range(8)], "steps": [8, 16, 24, 32], "cfg": [1, 2, 3, 4], "seed": [1, 2]}
    with pytest.raises(GridError) as exc:
        build_matrix(axes, max_cells=60)
    msg = str(exc.value)
    assert "超过安全上限" in msg and "256" in msg
    # 显式允许才放行（但仍有硬上限）
    m = build_matrix(axes, max_cells=60, allow_oversize=True)
    assert m["count"] == 256
    # 单维度也有上限：填太多值会明确报错，而不是悄悄丢掉
    huge = {"model": [f"m{i}" for i in range(40)], "steps": list(range(12))}
    with pytest.raises(GridError) as exc2:
        build_matrix(huge, allow_oversize=True)
    assert "最多支持 8 个值" in str(exc2.value)
    # 硬上限：各维度都在限内，但组合数超过 400 → 仍拒绝
    big = {"model": [f"m{i}" for i in range(8)], "steps": list(range(8)), "cfg": [1, 2, 3, 4, 5, 6, 7]}
    assert 8 * 8 * 7 > MAX_CELLS_HARD
    with pytest.raises(GridError) as exc3:
        build_matrix(big, allow_oversize=True)
    assert str(MAX_CELLS_HARD) in str(exc3.value)


def test_cell_key_is_filesystem_safe():
    k = cell_key({"model": "flux2/klein:4b", "steps": 8, "seed": 1})
    assert not re.search(r"[/:]", k) and "steps=8" in k


def _png(path: Path, color=(120, 30, 200)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 48), color).save(path)
    return path


async def test_run_all_cells_and_resume(cfg, tmp_path):
    calls = []

    async def image_fn(req):
        calls.append(req)
        p = _png(tmp_path / "imgs" / f"c{len(calls)}.png", (len(calls) * 9 % 255, 40, 90))
        return {"ok": True, "path": str(p), "job_id": f"job{len(calls)}", "params": {"seed": req.get("seed")}}

    runner = GridMatrixRunner(GridStore(cfg.data_dir), image_fn=image_fn, output_dir=tmp_path / "out")
    run = runner.create(axes_basic(), title="对比", prompt="a cat", aspect="1:1")
    res = await runner.run(run["id"])
    assert res["ok"] is True and res["done"] == 8 and res["failed"] == 0
    loaded = runner.store.load(run["id"])
    assert all(c["status"] == "done" for c in loaded["cells"])
    assert all(c["duration_s"] >= 0 for c in loaded["cells"])
    # 请求里的维度真的传下去了
    assert {c["steps"] for c in calls} == {8, 16}
    assert {c["cfg"] for c in calls} == {1, 3.5}
    # 断点续跑：再跑一次全部跳过，不重复出图
    before = len(calls)
    res2 = await runner.run(run["id"])
    assert res2["skipped"] == 8 and len(calls) == before


async def test_failed_cell_skipped_and_recorded(cfg, tmp_path):
    async def image_fn(req):
        if int(req.get("seed") or 0) == 999:
            return {"ok": False, "error": "CUDA out of memory（模拟）"}
        p = _png(tmp_path / "g" / f"s{req.get('seed')}.png")
        return {"ok": True, "path": str(p)}

    runner = GridMatrixRunner(GridStore(cfg.data_dir), image_fn=image_fn)
    run = runner.create({"steps": [8, 16], "seed": [999, 1]}, prompt="x")
    res = await runner.run(run["id"], skip_failed=True)
    assert res["ok"] is True
    assert res["done"] == 2 and res["failed"] == 2
    cells = runner.store.load(run["id"])["cells"]
    assert [c["status"] for c in cells].count("failed") == 2
    assert all("CUDA out of memory" in c["error"] for c in cells if c["status"] == "failed")


async def test_stop_keeps_progress(cfg, tmp_path):
    async def image_fn(req):
        p = _png(tmp_path / "h" / f"x{req.get('index')}.png")
        return {"ok": True, "path": str(p)}

    runner = GridMatrixRunner(GridStore(cfg.data_dir), image_fn=image_fn)
    run = runner.create({"steps": [1, 2, 3, 4], "seed": [7]}, prompt="x")
    runner.stop(run["id"])  # 点「停止」：一格都不跑，全部保留 pending 供续跑
    res = await runner.run(run["id"])
    assert res["run"]["status"] == "stopped"
    assert all(c["status"] == "pending" for c in res["run"]["cells"])


async def test_html_is_standalone_and_filterable(cfg, tmp_path):
    async def image_fn(req):
        p = _png(tmp_path / "i" / f"c{len(req.get('prompt') or '')}{req.get('steps')}.png")
        return {"ok": True, "path": str(p)}

    runner = GridMatrixRunner(GridStore(cfg.data_dir), image_fn=image_fn)
    run = runner.create({"model": ["realistic", "anime"], "steps": [8, 16], "cfg": [1]}, prompt="一只猫", aspect="1:1")
    await runner.run(run["id"])
    out = runner.build_html(run["id"])
    assert out["ok"] is True
    html = Path(out["html_path"]).read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html  # 零外链
    assert "data:image/png;base64," in html  # 图片内嵌
    assert html.count("data:image/png;base64,") == 4
    assert 'data-dim="model"' in html and 'data-dim="steps"' in html
    assert "参数与记录 JSON" in html and "duration_s" in html
    assert "addEventListener" in html and "zoom" in html
    # 页面里的 JSON 记录能被解析回来
    assert '"steps": 8' in html or '"steps":8' in html


async def test_html_requires_finished_cells(cfg, tmp_path):
    runner = GridMatrixRunner(GridStore(cfg.data_dir))
    run = runner.create({"steps": [8]}, prompt="x")
    res = runner.build_html(run["id"])
    assert res["ok"] is False and "还没有" in res["error"]


async def test_store_list_delete(cfg, tmp_path):
    async def image_fn(req):
        return {"ok": True, "path": str(_png(tmp_path / "j" / "a.png"))}

    store = GridStore(cfg.data_dir)
    runner = GridMatrixRunner(store, image_fn=image_fn)
    run = runner.create({"steps": [8]}, prompt="x", title="列表测试")
    await runner.run(run["id"])
    items = store.list()
    assert items and items[0]["id"] == run["id"] and items[0]["done"] == 1
    assert store.delete(run["id"]) is True
    assert store.load(run["id"]) is None
