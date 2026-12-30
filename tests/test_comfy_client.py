import asyncio
import json

import httpx
import pytest

from app.comfy_client import (
    ComfyClient,
    ComfyError,
    ComfyOOMError,
    extract_outputs,
    history_error,
    history_ready,
    parse_ws_message,
)

WORKFLOW = {"1": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}}, "2": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}


def make_client(handler):
    transport = httpx.MockTransport(handler)
    async_client = httpx.AsyncClient(transport=transport, base_url="http://test")
    return ComfyClient("http://test", client=async_client)


async def test_submit_and_history_success():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt" and request.method == "POST":
            body = json.loads(request.content)
            assert body["prompt"] == WORKFLOW
            assert body["client_id"] == "cid"
            return httpx.Response(200, json={"prompt_id": "p1", "number": 1})
        if request.url.path == "/history/p1":
            calls["n"] += 1
            if calls["n"] < 2:
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"p1": {"outputs": {"1": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}})
        if request.url.path == "/view":
            return httpx.Response(200, content=b"PNGDATA")
        return httpx.Response(404)

    c = make_client(handler)
    pid = await c.submit(WORKFLOW, client_id="cid")
    assert pid == "p1"
    entry = await c.wait(pid, poll_interval=0.01, timeout=5, on_progress=lambda e: None)
    outs = extract_outputs(entry)
    assert outs[0]["filename"] == "out.png"
    data = await c.view_bytes("out.png")
    assert data == b"PNGDATA"


async def test_submit_validation_error():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "Prompt outputs failed validation"}, "node_errors": {"1": "bad"}})

    c = make_client(handler)
    with pytest.raises(ComfyError) as exc:
        await c.submit(WORKFLOW)
    assert "拒绝了工作流" in str(exc.value)
    assert not exc.value.is_oom


async def test_wait_detects_oom():
    def handler(request):
        return httpx.Response(
            200,
            json={"p1": {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [["execution_error", {"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory. Tried to allocate 1 GiB"}]]}}},
        )

    c = make_client(handler)
    with pytest.raises(ComfyOOMError):
        await c.wait("p1", poll_interval=0.01, timeout=2)


async def test_wait_detects_interrupt_and_cancel():
    cancel = asyncio.Event()
    cancel.set()

    def handler(request):
        if request.url.path == "/interrupt":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={})

    c = make_client(handler)
    with pytest.raises(ComfyError) as exc:
        await c.wait("p1", poll_interval=0.01, timeout=2, cancel_event=cancel)
    assert "取消" in str(exc.value)


async def test_free_upload_stats():
    seen = {}

    def handler(request):
        if request.url.path == "/free":
            seen["free"] = json.loads(request.content)
            return httpx.Response(200, text="")
        if request.url.path == "/upload/image":
            seen["upload"] = request.headers.get("content-type", "")
            return httpx.Response(200, json={"name": "in.png", "subfolder": "lvstudio", "type": "input"})
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {"os": "nt"}, "devices": [{"vram_total": 8}]})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        return httpx.Response(404)

    c = make_client(handler)
    assert await c.free(True, True) is True
    assert seen["free"] == {"unload_models": True, "free_memory": True}
    name = await c.upload_image("in.png", b"abc", subfolder="lvstudio")
    assert name == "lvstudio/in.png"
    assert "multipart" in seen["upload"]
    assert (await c.system_stats())["devices"][0]["vram_total"] == 8
    assert "queue_running" in await c.queue()


def test_history_helpers_and_ws_parse():
    assert history_error({"status": {"status_str": "success"}}) is None
    err = history_error({"status": {"status_str": "error", "messages": [["execution_error", {"exception_type": "RuntimeError", "exception_message": "boom"}]]}})
    assert "boom" in err
    assert history_ready({"status": {"completed": True}}) is True
    assert extract_outputs({"outputs": {"9": {"images": [{"filename": "a.png"}]}}})[0]["filename"] == "a.png"
    msg = parse_ws_message(json.dumps({"type": "progress", "data": {"value": 5, "max": 20, "prompt_id": "p"}}))
    assert msg["type"] == "progress" and msg["percent"] == 25.0
    assert parse_ws_message(json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "p"}}))["node"] is None
    assert parse_ws_message(b"\x89PNGbinary") is None
    assert parse_ws_message("not json") is None
