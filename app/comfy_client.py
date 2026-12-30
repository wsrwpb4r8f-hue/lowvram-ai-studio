"""ComfyUI 官方 HTTP/WebSocket API 客户端。

参考（2026-12 查阅）：
- https://docs.comfy.org/development/comfyui-server/comms_routes
- https://docs.comfy.org/development/comfyui-server/api-examples
- https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/script_examples/basic_api_example.py

用到的官方端点：/prompt (POST 提交, GET 队列信息), /history/{id}, /view,
/upload/image, /free, /interrupt, /queue, /system_stats, /ws。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Awaitable, Callable

import httpx

from .error_translator import is_oom_text


class ComfyError(Exception):
    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details

    @property
    def is_oom(self) -> bool:
        return is_oom_text(self.message + " " + json.dumps(self.details or {}, ensure_ascii=False, default=str))


class ComfyOOMError(ComfyError):
    @property
    def is_oom(self) -> bool:
        return True


def extract_outputs(history_entry: dict) -> list[dict]:
    """从 /history/{prompt_id} 条目里拿出输出文件引用。"""
    out: list[dict] = []
    for node_id, node_out in (history_entry.get("outputs") or {}).items():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "gifs", "videos", "audio", "files"):
            items = node_out.get(key) or []
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and it.get("filename"):
                    out.append(
                        {
                            "node_id": node_id,
                            "filename": it.get("filename"),
                            "subfolder": it.get("subfolder", ""),
                            "type": it.get("type", "output"),
                            "kind": key,
                        }
                    )
    return out


def history_error(history_entry: dict) -> str | None:
    """判断 history 条目里是否记录了执行错误；无错误返回 None。"""
    status = history_entry.get("status") or {}
    if status.get("status_str") == "error":
        msgs = status.get("messages") or []
        for item in msgs:
            try:
                event, data = item[0], item[1]
            except Exception:
                continue
            if event in ("execution_error", "execution_interrupted"):
                msg = (data or {}).get("exception_message") or event
                exc_type = (data or {}).get("exception_type") or ""
                head = f"{exc_type}: {msg}" if exc_type else str(msg)
                # v4.1.0：如果 ComfyUI 带回了 traceback，也附上最后 20 行（不再只留一行异常名）
                tb = (data or {}).get("traceback")
                if isinstance(tb, list) and tb:
                    tail = "\n".join(str(x).rstrip() for x in tb[-20:]).strip()
                    if tail:
                        return head + "\n" + tail[-4000:]
                return head
        return "ComfyUI 执行失败（status=error）"
    return None


def history_ready(history_entry: dict) -> bool:
    status = history_entry.get("status") or {}
    if status.get("completed") is True:
        return True
    if status.get("status_str") in ("success", "error"):
        return True
    return bool(extract_outputs(history_entry))


def parse_ws_message(raw: str | bytes | dict) -> dict | None:
    """解析 ComfyUI /ws 文本帧（progress/executing/execution_error 等），二进制预览帧返回 None。"""
    if isinstance(raw, (bytes, bytearray)):
        if raw[:1] in (b"{",):
            try:
                raw = raw.decode("utf-8")
            except Exception:
                return None
        else:
            return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if not isinstance(raw, dict):
        return None
    mtype = raw.get("type")
    data = raw.get("data") or {}
    if mtype == "progress":
        value, mx = data.get("value", 0), data.get("max", 1) or 1
        return {"type": "progress", "percent": round(min(100.0, value / mx * 100.0), 1), "value": value, "max": mx, "prompt_id": data.get("prompt_id")}
    if mtype == "executing":
        return {"type": "executing", "node": data.get("node"), "prompt_id": data.get("prompt_id")}
    if mtype == "execution_start":
        return {"type": "execution_start", "prompt_id": data.get("prompt_id")}
    if mtype == "execution_error":
        return {"type": "execution_error", "prompt_id": data.get("prompt_id"), "message": data.get("exception_message", "")}
    if mtype == "executed":
        return {"type": "executed", "node": data.get("node"), "prompt_id": data.get("prompt_id")}
    if mtype in ("status", "execution_cached", "execution_interrupted", "execution_success"):
        return {"type": mtype, "prompt_id": data.get("prompt_id")}
    return {"type": mtype or "unknown"}


class ComfyClient:
    """异步 ComfyUI 客户端；可注入 httpx.AsyncClient（测试用 MockTransport）。

    v4.0.0：ComfyUI v0.50.0（2026-12-22）起，不带 ``/api`` 前缀调用 API 路由会打弃用警告
    （官方 changelog：“Routes called without the /api prefix log a deprecation warning once”）。
    这里优先走 ``/api/...``；若对方返回 404（旧版或自定义服务）自动回退到无前缀，并记住结果。
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8188", client: httpx.AsyncClient | None = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._own_client = client is None
        self.timeout = timeout
        self._prefix: str | None = None  # 探测到的路由前缀："/api" 或 ""

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._own_client:
            await self._client.aclose()
            self._client = None

    def _url(self, path: str) -> str:
        # 注入的 MockTransport client 可能不带 base_url
        base = str(self.client.base_url).rstrip("/") if self.client.base_url else self.base_url
        return base + path

    async def _request(self, method: str, path: str, **kw) -> httpx.Response:
        """带前缀自动探测/回退的请求：先试 /api 前缀，404 则回退无前缀。"""
        if self._prefix is not None:
            return await self.client.request(method, self._url(self._prefix + path), **kw)
        r = await self.client.request(method, self._url("/api" + path), **kw)
        if r.status_code == 404:
            r2 = await self.client.request(method, self._url(path), **kw)
            if r2.status_code != 404 or method != "GET":
                self._prefix = ""
                return r2
            self._prefix = ""
            return r2
        self._prefix = "/api"
        return r

    async def system_stats(self) -> dict:
        r = await self._request("GET", "/system_stats")
        r.raise_for_status()
        return r.json()

    async def is_alive(self) -> bool:
        try:
            await self.system_stats()
            return True
        except Exception:
            return False

    async def free(self, unload_models: bool = True, free_memory: bool = True) -> bool:
        r = await self._request("POST", "/free", json={"unload_models": unload_models, "free_memory": free_memory})
        r.raise_for_status()
        return True

    async def queue(self) -> dict:
        r = await self._request("GET", "/queue")
        r.raise_for_status()
        return r.json()

    async def interrupt(self) -> bool:
        r = await self._request("POST", "/interrupt")
        r.raise_for_status()
        return True

    async def object_info(self, node_cls: str = "") -> dict:
        """读 /object_info（可选单个节点）：用于预检节点是否存在与读取下拉列表。"""
        path = f"/object_info/{node_cls}" if node_cls else "/object_info"
        r = await self._request("GET", path)
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, dict) else {}

    async def submit(self, prompt: dict, client_id: str | None = None) -> str:
        payload: dict[str, Any] = {"prompt": prompt}
        if client_id:
            payload["client_id"] = client_id
        r = await self._request("POST", "/prompt", json=payload)
        if r.status_code == 400:
            try:
                body = r.json()
            except Exception:
                body = {"raw": r.text[:500]}
            err = body.get("error") or {}
            node_errors = body.get("node_errors") or {}
            detail = err.get("message") if isinstance(err, dict) else str(err)
            raise ComfyError(f"ComfyUI 拒绝了工作流：{detail or '参数校验失败'}", {"error": err, "node_errors": node_errors})
        r.raise_for_status()
        data = r.json()
        if "prompt_id" not in data:
            raise ComfyError("ComfyUI 没有返回 prompt_id", data)
        return data["prompt_id"]

    async def get_history(self, prompt_id: str) -> dict | None:
        r = await self._request("GET", f"/history/{prompt_id}")
        r.raise_for_status()
        data = r.json()
        return data.get(prompt_id) if isinstance(data, dict) else None

    async def upload_image(self, filename: str, data: bytes, subfolder: str = "", overwrite: bool = True) -> str:
        files = {"image": (filename, data, "application/octet-stream")}
        form = {"type": "input", "overwrite": "true" if overwrite else "false"}
        if subfolder:
            form["subfolder"] = subfolder
        r = await self._request("POST", "/upload/image", files=files, data=form)
        r.raise_for_status()
        info = r.json()
        name = info.get("name", filename)
        sub = info.get("subfolder") or ""
        return f"{sub}/{name}" if sub else name

    async def view_bytes(self, filename: str, subfolder: str = "", type: str = "output") -> bytes:
        r = await self._request(
            "GET", "/view", params={"filename": filename, "subfolder": subfolder, "type": type}
        )
        r.raise_for_status()
        return r.content

    async def wait(
        self,
        prompt_id: str,
        timeout: float = 900.0,
        poll_interval: float = 1.0,
        on_progress: Callable[[dict], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        clock=time.monotonic,
    ) -> dict:
        """轮询 /history 直到完成；OOM 抛 ComfyOOMError，其他错误抛 ComfyError。"""
        start = clock()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                try:
                    await self.interrupt()
                except Exception:
                    pass
                raise ComfyError("用户已取消")
            entry = await self.get_history(prompt_id)
            if entry is not None:
                err = history_error(entry)
                outputs = extract_outputs(entry)
                if err:
                    if is_oom_text(err):
                        raise ComfyOOMError(err, entry.get("status"))
                    raise ComfyError(f"ComfyUI 执行出错：{err}", entry.get("status"))
                if history_ready(entry) and outputs:
                    if on_progress:
                        on_progress({"type": "done", "percent": 100.0})
                    return entry
                if history_ready(entry) and not outputs and ((entry.get("status") or {}).get("completed") is True):
                    return entry
            if clock() - start > timeout:
                raise ComfyError(f"等待 ComfyUI 出图超时（{int(timeout)} 秒）")
            if on_progress:
                on_progress({"type": "waiting", "elapsed": round(clock() - start, 1)})
            await asyncio.sleep(poll_interval)

    async def watch_ws(
        self,
        client_id: str,
        on_progress: Callable[[dict], Any],
        stop_event: asyncio.Event,
        prompt_id: str | None = None,
    ) -> None:
        """可选：连 /ws?clientId=... 实时收进度；缺少 websockets 库或连接失败时静默退出（轮询兜底）。"""
        try:
            import websockets  # type: ignore
        except Exception:
            return
        ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"
        try:
            async with websockets.connect(ws_url, open_timeout=3) as ws:
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    msg = parse_ws_message(raw)
                    if not msg:
                        continue
                    if prompt_id and msg.get("prompt_id") and msg["prompt_id"] != prompt_id:
                        continue
                    on_progress(msg)
        except Exception:
            return


async def run_workflow_once(
    client: ComfyClient,
    workflow: dict,
    *,
    timeout: float = 900.0,
    poll_interval: float = 1.0,
    on_progress: Callable[[dict], Any] | None = None,
) -> dict:
    pid = await client.submit(workflow)
    return await client.wait(pid, timeout=timeout, poll_interval=poll_interval, on_progress=on_progress)
