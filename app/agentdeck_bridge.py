"""AgentDeck ↔ lowvram-ai-studio 本机联动桥接（v2.0.0，默认关闭）。

设计要点（只读检查 /workspace/agentdeck@0.3.0 后按其真实契约编写）：
- AgentDeck `src/core/image.ts` 的 `openai-images` 通道：
    POST {base}/v1/images/generations，`Authorization: Bearer <key>`，body {model, prompt, n, size}，
    响应读 `data[].b64_json` 或 `data[].url` → 本模块 `POST /api/v2/bridge/v1/images/generations`。
- AgentDeck `src/core/video.ts` 的 `custom-rest` 预置：
    POST {base}{submitPath} → 找 videoUrlPath（如 data[0].url）或 taskIdPath（task_id）→
    GET {base}{statusPath}（{taskId} 占位），status 字段 failed/error/... 视为失败 →
    本模块 `POST /api/v2/bridge/videos` + `GET /api/v2/bridge/videos/{task_id}`。
- AgentDeck 渲染层直接 `<video src={videoUrl}>`（不带鉴权头）→ 文件 URL 用 HMAC 签名 + 过期时间。

安全铁律：
- 默认关闭；只接受回环来源（127.0.0.1 / ::1 / testclient），即使主服务因「手机遥控」监听 0.0.0.0 也不放行非回环来源；
- 共享 Bearer Token：`secrets.token_urlsafe(32)`，只存 config.local.json；`/api/config` 只显示打码；
  任何日志/响应不回显 Token；比较用 `hmac.compare_digest`；
- 限流（每分钟）+ 队列上限；
- 图片输入只接受 data URL（不做任意 URL 抓取，避免 SSRF）；文件下载只读「输出目录内、且属于该任务」的成品（防路径穿越）。
- 所有涉及本机 ComfyUI / WanGP 的真实生成路径均「未验证，等本机实测」。
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from . import __version__
from .lan_remote import is_loopback_host
from .security import mask_secret

TOKEN_BYTES = 32
MAX_BODY_PROMPT = 4000
MAX_IMAGES_N = 4


class BridgeError(Exception):
    def __init__(self, status_code: int, detail: str, headers: dict | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers or {}


def _client_host(request: Request) -> str:
    return getattr(getattr(request, "client", None), "host", "") or ""


# ---------------- 纯函数 ----------------
def parse_size(size: Any, default: tuple[int, int] = (1024, 1024)) -> tuple[int, int]:
    """解析 '1024x1024' / '1024*1024' → (w, h)，夹在 64..2048 并对齐 8 的倍数。"""
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            w, h = int(size[0]), int(size[1])
            return _clamp_wh(w, h)
        except Exception:
            return default
    if isinstance(size, str) and size.strip():
        m = re.match(r"^\s*(\d+)\s*[xX*×]\s*(\d+)\s*$", size)
        if m:
            return _clamp_wh(int(m.group(1)), int(m.group(2)))
    return default


def _clamp_wh(w: int, h: int) -> tuple[int, int]:
    w = max(64, min(2048, int(w)))
    h = max(64, min(2048, int(h)))
    return (max(64, (w // 8) * 8), max(64, (h // 8) * 8))


def resolve_template(model: str | None, template_ids: list[str], default: str = "realistic") -> str:
    """把 AgentDeck 填的「模型名」映射到工作台模板 id。未知名字回退默认（不报错，保证云端额度耗尽时可无缝切本地）。"""
    m = (model or "").strip().lower()
    if not m:
        return default
    for tid in template_ids:
        if m == tid.lower():
            return tid
    if "sdxl" in m or "sd_xl" in m or "illustrious" in m or "pony" in m:
        return "anime" if "anime" in template_ids else default
    if "flux" in m or "klein" in m or "real" in m:
        return "realistic" if "realistic" in template_ids else default
    if "guofeng" in m or "chinese" in m or "ink" in m:
        return "guofeng" if "guofeng" in template_ids else default
    if "cinematic" in m or "film" in m or "movie" in m:
        return "cinematic" if "cinematic" in template_ids else default
    return default


def resolve_video_model(model: str | None, default_model_type: str) -> str:
    m = (model or "").strip().lower()
    if not m:
        return default_model_type
    allowed = {"minimax_h3_fl2va", "minimax_h3_fl2va_pruned", "minimax_h3_ref2va", "minimax_h3_ref2va_pruned"}
    if m in allowed:
        return m
    if "ref2va" in m:
        return "minimax_h3_ref2va_pruned"
    if "fl2va" in m or "h3" in m or "minimax" in m:
        return "minimax_h3_fl2va_pruned"
    return default_model_type


def is_data_url(s: Any) -> bool:
    return isinstance(s, str) and bool(re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,", s))


def sanitize_data_url(s: str, max_bytes: int = 16 * 1024 * 1024) -> str:
    """校验 data URL 并限制解码大小，避免超大数据 URL 拖垮内存。"""
    if not is_data_url(s):
        raise BridgeError(400, "图片必须是 image/* 的 data URL（base64 内联）")
    b64 = s.split(",", 1)[1]
    if len(b64) > max_bytes * 4 // 3 + 16:
        raise BridgeError(413, "图片太大（上限 16MB）")
    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception:
        raise BridgeError(400, "data URL 的 base64 无法解码")
    if len(raw) > max_bytes:
        raise BridgeError(413, "图片太大（上限 16MB）")
    return s


# ---------------- 状态 ----------------
class BridgeState:
    def __init__(self, config, jobs, gallery, clock=time.time):
        self.config = config
        self.jobs = jobs
        self.gallery = gallery
        self.clock = clock
        self._rate: dict[str, deque] = {}
        self.bridge_jobs: dict[str, float] = {}  # job_id -> submitted_at

    # ---- 配置 ----
    @property
    def enabled(self) -> bool:
        return bool(self.config.get("bridge.enabled", False))

    @property
    def rate_limit(self) -> int:
        return max(1, int(self.config.get("bridge.rate_limit_per_min", 20)))

    @property
    def max_queue(self) -> int:
        return max(1, int(self.config.get("bridge.max_queue", 8)))

    @property
    def url_expire_s(self) -> int:
        return max(60, int(self.config.get("bridge.url_expire_s", 6 * 3600)))

    def token(self) -> str:
        return str(self.config.get("bridge.token", "") or "")

    def ensure_token(self, *, rotate: bool = False) -> str:
        tok = self.token()
        if rotate or not tok or len(tok) < 32:
            tok = secrets.token_urlsafe(TOKEN_BYTES)
            self.config.set("bridge.token", tok)
            self.config.set("bridge.token_created_at", self.clock())
            self.config.save()
        return tok

    def rotate_token(self) -> str:
        return self.ensure_token(rotate=True)

    def verify_token(self, candidate: str | None) -> bool:
        tok = self.token()
        if not tok or not candidate:
            return False
        return hmac.compare_digest(str(candidate), tok)

    def masked_token(self) -> str:
        return mask_secret(self.token()) if self.token() else ""

    # ---- 限流 ----
    def check_rate(self, key: str) -> None:
        now = self.clock()
        q = self._rate.setdefault(key, deque())
        cutoff = now - 60.0
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.rate_limit:
            retry = max(1, int(q[0] + 60.0 - now))
            raise BridgeError(429, f"请求太频繁（限流 {self.rate_limit} 次/分钟），请 {retry} 秒后再试", {"Retry-After": str(retry)})
        q.append(now)

    # ---- 队列 ----
    def _active(self) -> list[str]:
        out = []
        for jid in list(self.bridge_jobs.keys()):
            j = self.jobs.get_job(jid)
            if j is None:
                self.bridge_jobs.pop(jid, None)
                continue
            if j.status in ("queued", "running", "retrying"):
                out.append(jid)
        return out

    def active_count(self) -> int:
        return len(self._active())

    def ensure_queue_room(self) -> None:
        if self.active_count() >= self.max_queue:
            raise BridgeError(429, f"本机桥接队列已满（{self.max_queue} 个任务在跑），请稍后再试")

    def track(self, job_id: str) -> None:
        self.bridge_jobs[job_id] = self.clock()
        # 清理 6 小时前已结束的记录
        cutoff = self.clock() - 6 * 3600
        for jid in [k for k, ts in self.bridge_jobs.items() if ts < cutoff]:
            j = self.jobs.get_job(jid)
            if j is None or j.status not in ("queued", "running", "retrying"):
                self.bridge_jobs.pop(jid, None)

    # ---- 签名文件 URL ----
    def _sign(self, job_id: str, filename: str, exp: int) -> str:
        key = self.token().encode("utf-8")
        msg = f"{job_id}:{filename}:{exp}".encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def sign_url(self, job_id: str, filename: str, base_url: str = "") -> str:
        exp = int(self.clock()) + self.url_expire_s
        sig = self._sign(job_id, filename, exp)
        base = (base_url or f"http://127.0.0.1:{int(self.config.get('lan.port', 8765))}").rstrip("/")
        return f"{base}/api/v2/bridge/files/{job_id}/{filename}?exp={exp}&sig={sig}"

    def verify_file_sig(self, job_id: str, filename: str, exp: int, sig: str) -> tuple[bool, str]:
        if exp < int(self.clock()):
            return False, "签名已过期"
        expect = self._sign(job_id, filename, exp)
        if not hmac.compare_digest(expect, sig or ""):
            return False, "签名不匹配"
        return True, ""

    # ---- 管理配置视图 ----
    def public_config(self) -> dict:
        return {
            "enabled": self.enabled,
            "token_masked": self.masked_token(),
            "token_set": bool(self.token()),
            "token_created_at": self.config.get("bridge.token_created_at", 0),
            "rate_limit_per_min": self.rate_limit,
            "max_queue": self.max_queue,
            "url_expire_s": self.url_expire_s,
            "loopback_only": True,
            "port": int(self.config.get("lan.port", 8765)),
            "note": "默认关闭；只绑 127.0.0.1（拒绝任何非回环来源）；共享 Bearer Token 只存本机 config.local.json。",
            "unverified": True,
        }

    # ---- 任务视图 ----
    def _items_with_urls(self, job, base_url: str) -> list[dict]:
        items = ((job.result or {}).get("items") or []) if job.result else []
        out = []
        for it in items:
            fn = it.get("filename") or Path(it.get("path", "")).name
            if not fn:
                continue
            out.append({"filename": fn, "url": self.sign_url(job.id, fn, base_url), "path": it.get("path", "")})
        return out

    def job_status_payload(self, job, base_url: str = "") -> dict:
        mapping = {"queued": "queued", "running": "running", "retrying": "running", "done": "done", "failed": "error", "cancelled": "error"}
        st = mapping.get(job.status, job.status)
        items = self._items_with_urls(job, base_url) if job.status == "done" else []
        payload: dict[str, Any] = {
            "task_id": job.id,
            "id": job.id,
            "kind": job.kind,
            "status": st,
            "progress": job.progress,
            "stage": job.stage,
            "message": job.message,
            "error": job.error if job.status in ("failed", "cancelled") else "",
            "data": [{"url": it["url"], "filename": it["filename"]} for it in items],
            "items": items,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "unverified": True,
        }
        return payload

    # ---- 接入说明卡 ----
    def setup_card(self, templates: list[dict] | None = None, *, include_token: bool = False, base_url: str | None = None) -> dict:
        port = int(self.config.get("lan.port", 8765))
        host = base_url or f"http://127.0.0.1:{port}"
        tok = self.token() if include_token else "<Bridge Token：在本页点「显示/复制 Token」>"
        tpl_ids = [t["id"] for t in (templates or [])] or ["realistic", "anime", "guofeng", "ecommerce", "cinematic"]
        default_video = self.config.get("video.model_type", "minimax_h3_fl2va_pruned")
        card = {
            "title": "AgentDeck 本机联动接入卡（lowvram-ai-studio v2.0.0 桥接）",
            "warning": "Token 等同密码：只填进本机 AgentDeck，不要截图/发群/提交到 Git。",
            "bridge_enabled": self.enabled,
            "image_channel": {
                "类型": "OpenAI 兼容生图（openai-images）",
                "Base URL": f"{host}/api/v2/bridge",
                "完整地址": f"{host}/api/v2/bridge/v1/images/generations",
                "API Key": tok,
                "模型名（model）": "realistic",
                "可选模型名": ", ".join(tpl_ids),
                "说明": "AgentDeck 会把 base 拼成 /v1/images/generations；返回 data[0].b64_json 与 data[0].url。",
            },
            "video_channel": {
                "预设": "custom-rest（自定义 REST 视频接口）",
                "Base URL": host,
                "API Key": tok,
                "模型名（model）": default_video,
                "Submit Path": "/api/v2/bridge/videos",
                "Status Path": "/api/v2/bridge/videos/{taskId}",
                "taskIdPath": "task_id",
                "videoUrlPath": "data[0].url",
                "说明": "POST body 只需 {prompt}；可选 model / resolution / frames / seed / image(data URL 首帧)。",
            },
            "curl_examples": [
                f"curl -s {host}/api/v2/bridge/health -H \"Authorization: Bearer {tok}\"",
                f"curl -s {host}/api/v2/bridge/v1/images/generations -H \"Authorization: Bearer {tok}\" -H \"Content-Type: application/json\" -d '{{\"model\":\"realistic\",\"prompt\":\"a cat on a windowsill, soft light\",\"n\":1,\"size\":\"1024x1024\"}}'",
                f"curl -s {host}/api/v2/bridge/videos -H \"Authorization: Bearer {tok}\" -H \"Content-Type: application/json\" -d '{{\"prompt\":\"a cat stretches on a windowsill, slow push-in\"}}'",
            ],
            "security_notes": [
                "桥接默认关闭；开启后只接受 127.0.0.1 访问（非回环来源一律 403）",
                "Authorization: Bearer <Bridge Token>；令牌只存本机 config.local.json，/api/config 只显示打码",
                "限流 " + str(self.rate_limit) + " 次/分钟；队列上限 " + str(self.max_queue) + " 个任务",
                "文件 URL 带 HMAC 签名，默认 " + str(self.url_expire_s // 3600) + " 小时过期",
            ],
            "unverified": "AgentDeck 联合实测未做；本卡按 AgentDeck 0.3.0 源码字段编写（image.ts / video.ts）。",
        }
        lines = [
            f"# {card['title']}",
            "",
            "## 图像通道（AgentDeck → 设置 → 图像通道 → OpenAI 兼容）",
            f"- Base URL：{card['image_channel']['Base URL']}",
            f"- API Key：{card['image_channel']['API Key']}",
            f"- 模型：{card['image_channel']['模型名（model）']}（可选：{card['image_channel']['可选模型名']}）",
            "",
            "## 视频通道（AgentDeck → 视频通道 → 自定义 REST）",
            f"- Base URL：{card['video_channel']['Base URL']}",
            f"- API Key：{card['video_channel']['API Key']}",
            f"- Submit Path：{card['video_channel']['Submit Path']}",
            f"- Status Path：{card['video_channel']['Status Path']}",
            f"- taskIdPath：{card['video_channel']['taskIdPath']}",
            f"- videoUrlPath：{card['video_channel']['videoUrlPath']}",
            f"- 模型：{card['video_channel']['模型名（model）']}",
            "",
            "## 自检 curl",
            "```bash",
            *card["curl_examples"],
            "```",
            "",
            "## 安全说明",
            *["- " + s for s in card["security_notes"]],
            "",
            "> " + card["warning"],
        ]
        card["markdown"] = "\n".join(lines)
        return card


# ---------------- 路由 ----------------
def build_bridge_router(ctx) -> APIRouter:
    router = APIRouter(prefix="/api/v2/bridge", tags=["bridge"])
    state: BridgeState = ctx.bridge

    def _base_url(request: Request) -> str:
        return str(request.base_url).rstrip("/")

    def _check_loopback(request: Request) -> str:
        host = _client_host(request)
        if not is_loopback_host(host):
            raise HTTPException(403, "本机桥接只接受 127.0.0.1 访问")
        return host

    def _authed(request: Request) -> str:
        """公开桥接端点的鉴权：回环 + 已开启 + Bearer Token + 限流。返回客户端 key。"""
        host = _check_loopback(request)
        if not state.enabled:
            raise HTTPException(503, "本机桥接未开启：请在「设置 → AgentDeck 本机桥接」开启")
        auth = request.headers.get("authorization") or ""
        tok = ""
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
        if not tok:
            tok = (request.headers.get("x-bridge-token") or "").strip()
        if not state.verify_token(tok):
            raise HTTPException(401, "Bridge Token 无效或缺失（Authorization: Bearer <token>）", headers={"WWW-Authenticate": "Bearer"})
        try:
            state.check_rate(f"bridge:{host}")
        except BridgeError as exc:
            raise HTTPException(exc.status_code, exc.detail, headers=exc.headers)
        return host

    def _admin(request: Request) -> None:
        _check_loopback(request)

    # ===== 管理端点（仅回环，供本机 UI 使用，不需 Bridge Token）=====
    @router.get("/config")
    async def bridge_config_get(request: Request):
        _admin(request)
        return state.public_config()

    @router.post("/config")
    async def bridge_config_set(request: Request, payload: dict):
        _admin(request)
        patch = payload.get("patch", payload) if isinstance(payload, dict) else {}
        cur = {
            "enabled": state.enabled,
            "rate_limit_per_min": state.rate_limit,
            "max_queue": state.max_queue,
            "url_expire_s": state.url_expire_s,
        }
        if "enabled" in patch:
            cur["enabled"] = bool(patch["enabled"])
        for k, lo, hi in (("rate_limit_per_min", 1, 600), ("max_queue", 1, 64), ("url_expire_s", 60, 24 * 3600)):
            if k in patch:
                try:
                    cur[k] = max(lo, min(hi, int(patch[k])))
                except Exception:
                    raise HTTPException(400, f"{k} 必须是整数")
        state.config.set("bridge.enabled", cur["enabled"])
        state.config.set("bridge.rate_limit_per_min", cur["rate_limit_per_min"])
        state.config.set("bridge.max_queue", cur["max_queue"])
        state.config.set("bridge.url_expire_s", cur["url_expire_s"])
        if cur["enabled"]:
            state.ensure_token()
        state.config.save()
        out = state.public_config()
        return out

    @router.post("/token")
    async def bridge_token(request: Request, payload: dict | None = None):
        _admin(request)
        rotate = bool((payload or {}).get("rotate", False))
        if rotate:
            tok = state.rotate_token()
        else:
            tok = state.ensure_token()
        # 只在回环管理端一次性返回明文（给用户复制到 AgentDeck），不写日志
        return {"token": tok, "rotated": rotate, "note": "请立刻复制到 AgentDeck 的 API Key；关闭页面后不再显示明文"}

    @router.get("/setup-card")
    async def bridge_setup_card(request: Request, with_token: bool = False, request_url: str = ""):
        _admin(request)
        templates = ctx.templates_summary() if hasattr(ctx, "templates_summary") else []
        return state.setup_card(templates, include_token=with_token, base_url=request_url or None)

    # ===== 公开端点（需 Bridge Token）=====
    @router.get("/health")
    async def bridge_health(request: Request):
        _authed(request)
        return {
            "ok": True,
            "service": "lowvram-ai-studio-bridge",
            "version": __version__,
            "enabled": True,
            "loopback_only": True,
            "queue": {"active": state.active_count(), "max": state.max_queue},
            "rate_limit_per_min": state.rate_limit,
            "time": time.time(),
            "unverified": True,
        }

    @router.get("/capabilities")
    async def bridge_capabilities(request: Request):
        _authed(request)
        templates = ctx.templates_summary() if hasattr(ctx, "templates_summary") else []
        return {
            "images": {
                "openai_endpoint": "/api/v2/bridge/v1/images/generations",
                "async_endpoint": "/api/v2/bridge/images",
                "templates": templates,
                "max_n": MAX_IMAGES_N,
                "size_range": "64..2048（对齐 8 的倍数）",
            },
            "videos": {
                "submit": "/api/v2/bridge/videos",
                "status": "/api/v2/bridge/videos/{taskId}",
                "job": "/api/v2/bridge/jobs/{job_id}",
                "taskIdPath": "task_id",
                "videoUrlPath": "data[0].url",
                "models": ["minimax_h3_fl2va_pruned", "minimax_h3_fl2va", "minimax_h3_ref2va_pruned", "minimax_h3_ref2va"],
                "resolutions": ["640x384", "832x480", "1280x720"],
                "frames": [81, 124, 241],
                "note": "生视频走 WanGP CLI 子进程（未验证，等本机实测）；image 字段仅接受 data URL 首帧。",
            },
            "limits": {"rate_limit_per_min": state.rate_limit, "max_queue": state.max_queue},
            "image_input_rule": "只接受 data:image/*;base64,... 内联图片（不接受 http(s) URL，避免 SSRF）",
            "unverified": True,
        }

    async def _wait_job(job, timeout_s: float):
        t0 = time.time()
        while job.status in ("queued", "running", "retrying"):
            if time.time() - t0 > timeout_s:
                return "timeout"
            await asyncio.sleep(0.05)
        return job.status

    @router.post("/images")
    async def bridge_images(request: Request, payload: dict):
        _authed(request)
        prompt = str((payload or {}).get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(400, "缺少 prompt")
        if len(prompt) > MAX_BODY_PROMPT:
            raise HTTPException(413, f"prompt 太长（上限 {MAX_BODY_PROMPT} 字符）")
        try:
            state.ensure_queue_room()
        except BridgeError as exc:
            raise HTTPException(exc.status_code, exc.detail)
        tpl_ids = ctx.template_ids() if hasattr(ctx, "template_ids") else ["realistic", "anime", "guofeng", "ecommerce", "cinematic"]
        template_id = payload.get("template_id") or resolve_template(payload.get("model"), tpl_ids)
        if template_id not in tpl_ids:
            template_id = resolve_template(template_id, tpl_ids)
        w, h = parse_size(payload.get("size") or [payload.get("width"), payload.get("height")], default=(0, 0))
        req: dict[str, Any] = {"template_id": template_id, "mode": "txt2img", "prompt": prompt}
        if w and h:
            req["width"], req["height"] = w, h
        if payload.get("aspect"):
            req["aspect"] = str(payload["aspect"])
        if payload.get("seed") is not None:
            try:
                req["seed"] = int(payload["seed"])
            except Exception:
                raise HTTPException(400, "seed 必须是整数")
        if payload.get("negative") or payload.get("negative_prompt"):
            req["negative"] = str(payload.get("negative") or payload.get("negative_prompt"))[:1000]
        if payload.get("loras"):
            if not isinstance(payload["loras"], list):
                raise HTTPException(400, "loras 必须是列表")
            req["loras"] = payload["loras"][:6]
        job = ctx.jobs.submit_image(req)
        state.track(job.id)
        if payload.get("wait"):
            st = await _wait_job(job, float(ctx.config.get("bridge.sync_timeout_s", 600)))
            if st == "timeout":
                return JSONResponse(state.job_status_payload(job, _base_url(request)), status_code=202)
            return state.job_status_payload(job, _base_url(request))
        return JSONResponse(state.job_status_payload(job, _base_url(request)), status_code=202)

    @router.post("/v1/images/generations")
    async def bridge_openai_images(request: Request, payload: dict):
        """OpenAI 兼容同步生图端（给 AgentDeck 的 openai-images 通道直接用）。"""
        _authed(request)
        body = payload or {}
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return JSONResponse({"error": {"message": "缺少 prompt", "type": "invalid_request_error"}}, status_code=400)
        if len(prompt) > MAX_BODY_PROMPT:
            return JSONResponse({"error": {"message": f"prompt 太长（上限 {MAX_BODY_PROMPT} 字符）", "type": "invalid_request_error"}}, status_code=413)
        try:
            n = int(body.get("n") or 1)
        except Exception:
            n = 1
        n = max(1, min(MAX_IMAGES_N, n))
        try:
            state.ensure_queue_room()
        except BridgeError as exc:
            return JSONResponse({"error": {"message": exc.detail, "type": "rate_limit_error", "code": "queue_full"}}, status_code=exc.status_code, headers=exc.headers)
        w, h = parse_size(body.get("size"), default=(1024, 1024))
        tpl_ids = ctx.template_ids() if hasattr(ctx, "template_ids") else ["realistic", "anime", "guofeng", "ecommerce", "cinematic"]
        template_id = resolve_template(body.get("model"), tpl_ids)
        base_req: dict[str, Any] = {"template_id": template_id, "mode": "txt2img", "prompt": prompt, "width": w, "height": h}
        if body.get("negative_prompt"):
            base_req["negative"] = str(body["negative_prompt"])[:1000]
        if body.get("seed") is not None:
            try:
                base_req["seed"] = int(body["seed"])
            except Exception:
                pass
        jobs = []
        for i in range(n):
            req = dict(base_req)
            if "seed" in req:
                req["seed"] = int(req["seed"]) + i
            job = ctx.jobs.submit_image(req)
            state.track(job.id)
            jobs.append(job)
        timeout_s = float(ctx.config.get("bridge.sync_timeout_s", 600))
        states = await asyncio.gather(*[_wait_job(j, timeout_s) for j in jobs])
        data: list[dict] = []
        errors: list[str] = []
        base_url = _base_url(request)
        for job, st in zip(jobs, states):
            if st == "done":
                for fn, it in _item_files(job):
                    try:
                        raw = Path(it["path"]).read_bytes()
                    except Exception as exc:
                        errors.append(f"读取成品失败：{exc}")
                        continue
                    entry: dict[str, Any] = {"url": state.sign_url(job.id, fn, base_url), "revised_prompt": prompt}
                    if (body.get("response_format") or "b64_json") == "b64_json" or not body.get("response_format"):
                        entry["b64_json"] = base64.b64encode(raw).decode()
                    data.append(entry)
            elif st == "failed":
                errors.append(job.error or job.message or "生成失败")
            elif st == "cancelled":
                errors.append("任务被取消")
            else:
                errors.append("生成超时（任务仍在后台队列中，可用 /api/v2/bridge/jobs/{id} 继续查）")
        if not data:
            return JSONResponse({"error": {"message": "；".join(errors) or "未生成任何图片", "type": "generation_failed"}}, status_code=502)
        return {"created": int(time.time()), "data": data, "model": body.get("model") or template_id, "note": "未验证，等本机实测：请在本机第一次调用时核对出图", "unverified": True}

    @router.post("/videos")
    async def bridge_videos(request: Request, payload: dict):
        _authed(request)
        body = payload or {}
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(400, "缺少 prompt")
        if len(prompt) > MAX_BODY_PROMPT:
            raise HTTPException(413, f"prompt 太长（上限 {MAX_BODY_PROMPT} 字符）")
        try:
            state.ensure_queue_room()
        except BridgeError as exc:
            raise HTTPException(exc.status_code, exc.detail)
        vcfg = ctx.config.get("video", {}) or {}
        model_type = resolve_video_model(body.get("model"), str(vcfg.get("model_type") or "minimax_h3_fl2va_pruned"))
        req: dict[str, Any] = {"prompt": prompt, "model_type": model_type, "mode": "t2v"}
        image = body.get("image")
        if image is not None:
            try:
                req["image_b64"] = sanitize_data_url(image)
            except BridgeError as exc:
                raise HTTPException(exc.status_code, exc.detail)
            req["mode"] = "i2v"
        refs = body.get("reference_images") or []
        if refs:
            if not isinstance(refs, list):
                raise HTTPException(400, "reference_images 必须是列表")
            try:
                req["ref_images_b64"] = [sanitize_data_url(r) for r in refs[:3]]
            except BridgeError as exc:
                raise HTTPException(exc.status_code, exc.detail)
        if body.get("resolution"):
            res = str(body["resolution"]).lower()
            if not re.match(r"^\d{2,4}x\d{2,4}$", res):
                raise HTTPException(400, "resolution 格式应为 宽x高，如 832x480")
            rw, rh = [int(x) for x in res.split("x")]
            if not (256 <= rw <= 2048 and 256 <= rh <= 2048):
                raise HTTPException(400, "resolution 超出范围（256..2048）")
            req["resolution"] = res
        if body.get("frames") is not None:
            try:
                fr = int(body["frames"])
            except Exception:
                raise HTTPException(400, "frames 必须是整数")
            if not (17 <= fr <= 512):
                raise HTTPException(400, "frames 超出范围（17..512）")
            req["frames"] = fr
        if body.get("steps") is not None:
            try:
                stp = int(body["steps"])
            except Exception:
                raise HTTPException(400, "steps 必须是整数")
            req["steps"] = max(1, min(50, stp))
        if body.get("seed") is not None:
            try:
                req["seed"] = int(body["seed"])
            except Exception:
                raise HTTPException(400, "seed 必须是整数")
        if body.get("profile"):
            req["profile"] = str(body["profile"])
        job = ctx.jobs.submit_video(req)
        state.track(job.id)
        return JSONResponse(state.job_status_payload(job, _base_url(request)), status_code=202)

    @router.get("/videos/{task_id}")
    async def bridge_video_status(task_id: str, request: Request):
        _authed(request)
        job = ctx.jobs.get_job(task_id)
        if job is None or task_id not in state.bridge_jobs:
            raise HTTPException(404, "找不到这个桥接任务")
        return state.job_status_payload(job, _base_url(request))

    @router.get("/jobs/{job_id}")
    async def bridge_job(job_id: str, request: Request):
        _authed(request)
        job = ctx.jobs.get_job(job_id)
        if job is None or job_id not in state.bridge_jobs:
            raise HTTPException(404, "找不到这个桥接任务")
        return state.job_status_payload(job, _base_url(request))

    @router.post("/jobs/{job_id}/cancel")
    async def bridge_job_cancel(job_id: str, request: Request):
        _authed(request)
        job = ctx.jobs.get_job(job_id)
        if job is None or job_id not in state.bridge_jobs:
            raise HTTPException(404, "找不到这个桥接任务")
        return {"ok": ctx.jobs.cancel_job(job_id)}

    @router.get("/files/{job_id}/{filename}")
    async def bridge_file(job_id: str, filename: str, request: Request, exp: int = Query(0), sig: str = Query("")):
        """签名文件下载：不走 Bearer（供 AgentDeck <video src>/<img src> 直接加载）。"""
        host = _client_host(request)
        if not is_loopback_host(host):
            # 允许同机渲染层访问；非回环来源即使签名正确也拒绝（签名 URL 不应外泄即可用）
            raise HTTPException(403, "本机桥接文件只允许 127.0.0.1 访问")
        if not state.enabled:
            raise HTTPException(503, "本机桥接未开启")
        ok, why = state.verify_file_sig(job_id, filename, int(exp), sig)
        if not ok:
            raise HTTPException(403, f"文件签名无效：{why}")
        job = ctx.jobs.get_job(job_id)
        if job is None or job_id not in state.bridge_jobs:
            raise HTTPException(404, "找不到这个桥接任务")
        # 只允许读取该任务 result.items 里列出的文件，且必须位于成品目录内（防路径穿越）
        for fn, it in _item_files(job):
            if fn == filename:
                p = Path(it["path"]).resolve()
                out_root = Path(ctx.config.output_dir).resolve()
                if p != out_root and out_root not in p.parents:
                    raise HTTPException(403, "只能读取成品目录内的文件")
                if not p.exists():
                    raise HTTPException(404, "文件不存在")
                return FileResponse(str(p), filename=fn)
        raise HTTPException(404, "该任务没有这个成品文件")

    return router


def _item_files(job) -> list[tuple[str, dict]]:
    items = ((job.result or {}).get("items") or []) if getattr(job, "result", None) else []
    out: list[tuple[str, dict]] = []
    for it in items:
        fn = it.get("filename") or Path(it.get("path", "")).name
        if fn and it.get("path"):
            out.append((fn, it))
    return out
