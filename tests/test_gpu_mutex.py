import pytest

from app.gpu_mutex import GpuBusyError, GpuMutex


class Clock:
    def __init__(self):
        self.t = 0.0

    async def sleep(self, s):
        self.t += s


async def test_first_acquire_no_switch_cost():
    calls = []
    m = GpuMutex(free_comfy=lambda: calls.append("free"), stop_wangp=lambda: calls.append("stopw"), free_mb=lambda: 8000.0, sleep=Clock().sleep)
    notes = await m.acquire("image")
    assert m.current == "image"
    assert calls == []
    # 同类型再次获取 → 什么都不用做
    assert await m.acquire("image") == []
    # 释放后
    await m.release("image")
    assert m.current is None


async def test_switch_image_to_video_frees_comfy_and_waits():
    clock = Clock()
    calls = []
    free_values = iter([3000.0, 5000.0, 7000.0])

    async def free_comfy():
        calls.append("free_comfy")

    async def stop_wangp():
        calls.append("stop_wangp")

    m = GpuMutex(
        free_comfy=free_comfy,
        stop_wangp=stop_wangp,
        free_mb=lambda: next(free_values),
        required_free_mb=6500,
        timeout_s=10,
        sleep=clock.sleep,
        log=lambda s: calls.append("log"),
    )
    await m.acquire("image")
    await m.release("image")
    # 手动设回 image 模拟正在生图
    m.current = "image"
    notes = await m.acquire("video")
    assert "free_comfy" in calls
    assert m.current == "video"
    assert clock.t == pytest.approx(2.0)  # 等了两次
    assert any("已调用 ComfyUI /free" in n for n in notes)
    assert any("显存已释放" in n for n in notes)


async def test_switch_video_to_image_stops_wangp():
    async def free_comfy():
        pass

    calls = []

    async def stop_wangp():
        calls.append("stop_wangp")

    m = GpuMutex(free_comfy=free_comfy, stop_wangp=stop_wangp, free_mb=lambda: 7000.0, required_free_mb=6500, sleep=Clock().sleep)
    await m.acquire("video")
    await m.release("video")
    m.current = "video"
    notes = await m.acquire("image")
    assert "stop_wangp" in calls
    assert m.current == "image"
    assert any("已停止 WanGP" in n for n in notes)


async def test_timeout_then_stop_comfy_fallback():
    clock = Clock()
    calls = []
    free_seq = iter([1000.0, 1000.0, 1000.0, 1000.0, 7000.0])

    async def free_comfy():
        calls.append("free")

    async def stop_comfy():
        calls.append("stop_comfy")
        return True

    m = GpuMutex(free_comfy=free_comfy, stop_comfy=stop_comfy, free_mb=lambda: next(free_seq), required_free_mb=6500, timeout_s=3, sleep=clock.sleep)
    m.current = "image"
    notes = await m.acquire("video")
    assert "stop_comfy" in calls
    assert m.current == "video"
    assert any("停止工作台拉起的 ComfyUI" in n for n in notes)


async def test_timeout_raises_chinese_error():
    clock = Clock()

    async def free_comfy():
        pass

    m = GpuMutex(free_comfy=free_comfy, stop_comfy=None, free_mb=lambda: 1000.0, required_free_mb=6500, timeout_s=2, sleep=clock.sleep)
    m.current = "image"
    with pytest.raises(GpuBusyError) as exc:
        await m.acquire("video")
    assert "显存不足" in str(exc.value)
    assert m.current == "image"


async def test_no_gpu_skips_wait():
    m = GpuMutex(free_comfy=None, free_mb=lambda: None, sleep=Clock().sleep)
    m.current = "image"
    notes = await m.acquire("video")
    assert m.current == "video"
    assert any("跳过" in n for n in notes)


async def test_invalid_task():
    m = GpuMutex()
    with pytest.raises(ValueError):
        await m.acquire("music")
    # v3.0：audio 是合法的第三类任务（配音/配乐）
    assert await m.acquire("audio") is not None
    assert m.current == "audio"
