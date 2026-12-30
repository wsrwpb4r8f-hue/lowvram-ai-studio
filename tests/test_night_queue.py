import asyncio
import json

import pytest

from app.night_queue import NightQueue


async def test_process_all_with_failure_skip_and_report(tmp_path):
    async def run_job(payload):
        if "bad" in payload.get("prompt", ""):
            raise RuntimeError("boom")
        return {"items": [{"path": "/x/" + payload["prompt"] + ".png"}]}

    q = NightQueue(tmp_path, run_job=run_job)
    q.add({"kind": "image", "prompt": "good1"})
    q.add({"kind": "image", "prompt": "bad1"})
    q.add({"kind": "image", "prompt": "good2"})
    report = await q.process_all()
    assert report["done"] == 2 and report["failed"] == 1 and report["pending_left"] == 0
    assert "bad1" in report["text"] and "成功：2" in report["text"]
    assert report["shutdown_triggered"] is False  # 自动关机默认关闭
    assert report["report_path"] and tmp_path.joinpath(report["report_path"]).name.startswith("night_queue_report_")
    statuses = [it["status"] for it in q.list()]
    assert statuses == ["done", "failed", "done"]


async def test_shutdown_only_when_enabled(tmp_path):
    calls = []

    async def run_job(payload):
        return {"ok": True}

    async def shutdown_fn():
        calls.append("shutdown")

    q = NightQueue(tmp_path, run_job=run_job, shutdown_fn=shutdown_fn, shutdown_enabled=False)
    q.add({"prompt": "a"})
    r = await q.process_all()
    assert calls == [] and r["shutdown_triggered"] is False

    q2 = NightQueue(tmp_path / "q2", run_job=run_job, shutdown_fn=shutdown_fn, shutdown_enabled=True)
    q2.add({"prompt": "a"})
    r2 = await q2.process_all()
    assert calls == ["shutdown"] and r2["shutdown_triggered"] is True


async def test_breakpoint_resume(tmp_path):
    # 模拟上次崩溃时有一条卡在 running
    qfile = tmp_path / "night_queue.json"
    qfile.write_text(json.dumps({"items": [{"id": "a1", "kind": "image", "payload": {"prompt": "x"}, "status": "running", "attempts": 1}, {"id": "b2", "kind": "image", "payload": {"prompt": "y"}, "status": "pending", "attempts": 0}]}), encoding="utf-8")
    ran = []

    async def run_job(payload):
        ran.append(payload["prompt"])
        return {"ok": True}

    q = NightQueue(tmp_path, run_job=run_job)
    # 加载时把 running 恢复为 pending（断点续跑）
    assert q.list()[0]["status"] == "pending"
    assert "断点续跑" in q.list()[0]["note"]
    report = await q.process_all()
    assert report["done"] == 2 and ran == ["x", "y"]
    assert len(q.list()) == 2


async def test_stop_keeps_remaining_pending(tmp_path):
    q = None
    ran = []

    async def run_job(payload):
        ran.append(payload["prompt"])
        q.stop()
        return {"ok": True}

    q = NightQueue(tmp_path, run_job=run_job)
    q.add({"prompt": "first"})
    q.add({"prompt": "second"})
    report = await q.process_all()
    assert ran == ["first"]
    assert report["done"] == 1 and report["pending_left"] == 1
    assert q.list()[1]["status"] == "pending"
    # 下次可继续跑剩下那条
    q.stop_requested = False
    q.run_job = None
    q.run_job = lambda payload: asyncio.sleep(0, result={"ok": True})
    r2 = await q.process_all()
    assert r2["done"] == 2 and r2["pending_left"] == 0


def test_queue_operations(tmp_path):
    q = NightQueue(tmp_path)
    it = q.add({"kind": "video", "prompt": "p"})
    assert it["status"] == "pending" and q.pending_count() == 1
    assert q.cancel_pending() == 1
    assert q.pending_count() == 0
    q.add({"prompt": "p2"})
    assert q.clear_finished() >= 1  # 清掉 cancelled
    item = q.list()[0]
    assert item["status"] == "pending"
