import pytest

from app.oom_retry import (
    build_retry_ladder,
    run_with_oom_retry,
    run_with_oom_retry_async,
)


class FakeOOM(Exception):
    is_oom = True


def test_ladder_three_steps_image():
    params = {"width": 1024, "height": 1024, "steps": 28, "cfg": 5.5, "low_vram": False}
    ladder = build_retry_ladder(params, "image")
    assert len(ladder) == 3
    # ① 低显存选项（新版用 reserve-vram，而不是无效的 --lowvram）
    assert ladder[0].params["low_vram"] is True
    assert ladder[0].params["tiled_vae"] is True
    assert ladder[0].params["reserve_vram_gb"] == 1.5
    assert "reserve-vram" in ladder[0].changes[0]
    assert "lowvram" in ladder[0].changes[0]
    # ② 降分辨率 75%
    assert ladder[1].params["width"] == 768 and ladder[1].params["height"] == 768
    assert "分辨率" in ladder[1].changes[0]
    # ③ 减步数
    assert ladder[2].params["steps"] < ladder[1].params["steps"]
    # 原参数不被改动
    assert params["low_vram"] is False and params["width"] == 1024


def test_ladder_video_three_steps():
    params = {"resolution": "832x480", "width": 832, "height": 480, "frames": 124, "steps": 8, "low_vram_level": 0}
    ladder = build_retry_ladder(params, "video")
    assert ladder[0].params["low_vram_level"] == 1
    assert "--profile 4.5" in ladder[0].changes[0]
    assert ladder[1].params["resolution"] == "624x360"
    assert ladder[2].params["frames"] == 74  # 124*0.6
    assert ladder[2].params["steps"] == 6
    assert ladder[2].params["low_vram_level"] == 2
    assert any("--profile 5" in c for c in ladder[2].changes)


def test_success_first_attempt_no_retry():
    calls = []

    def fn(p):
        calls.append(p)
        return "ok"

    out = run_with_oom_retry(fn, {"width": 1024, "height": 1024, "steps": 20}, "image")
    assert out.success and out.result == "ok"
    assert len(calls) == 1 and len(out.attempts) == 1
    assert out.changes_log == []


def test_oom_retry_succeeds_after_adjusting():
    seen = []
    changes = []

    def fn(p):
        seen.append(p)
        if len(seen) <= 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return p

    out = run_with_oom_retry(
        fn,
        {"width": 1024, "height": 1024, "steps": 20, "cfg": 6.0},
        "image",
        on_change=lambda n, ch, p: changes.append((n, ch)),
    )
    assert out.success is True
    assert len(seen) == 3  # 原参数 + 2 次重试
    assert out.final_params["low_vram"] is True
    assert out.final_params["width"] == 768
    assert len(changes) == 2
    assert any("第 1 次重试" in c for c in out.changes_log)
    assert any("第 2 次重试" in c for c in out.changes_log)
    # 每次重试记录都带上了改动说明
    assert out.attempts[1].changes and out.attempts[2].changes


def test_oom_exhausts_three_retries():
    calls = []

    def fn(p):
        calls.append(p)
        raise FakeOOM("CUDA out of memory")

    out = run_with_oom_retry(fn, {"width": 1024, "height": 1024, "steps": 20}, "image")
    assert out.success is False
    assert len(calls) == 4  # 1 次原参数 + 3 次重试
    assert len(out.attempts) == 4
    assert len(out.changes_log) == 3
    assert "3 次" in out.error or "重试" in out.error


def test_non_oom_error_does_not_retry():
    calls = []

    def fn(p):
        calls.append(p)
        raise RuntimeError("Connection refused")

    out = run_with_oom_retry(fn, {"width": 1024, "height": 1024, "steps": 20}, "image")
    assert out.success is False
    assert len(calls) == 1
    assert "Connection refused" in out.error


async def test_async_variant():
    calls = []

    async def fn(p):
        calls.append(p)
        if len(calls) < 3:
            raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory")
        return p

    async def on_change(n, ch, p):
        return None

    out = await run_with_oom_retry_async(fn, {"resolution": "832x480", "width": 832, "height": 480, "frames": 124, "steps": 8}, "video", on_change=on_change)
    assert out.success
    assert len(calls) == 3
    assert out.final_params["low_vram_level"] == 1
    assert out.final_params["width"] == 624
