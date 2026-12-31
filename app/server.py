"""FastAPI 后端：中文工作台的 HTTP 接口 + 静态前端。"""
from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, doctor, error_translator, experimental, oneclick_templates, prompt_cards, prompt_tools, setup_wizard, storyboard, v43_presets, wildcards
from .agentdeck_bridge import BridgeState, build_bridge_router
from .audio_pipeline import AudioPipeline, AudioRegistry
from .backup_center import BackupCenter, BackupError
from .grid_matrix import GridError, GridMatrixRunner, GridStore
from .projects import ProjectError, ProjectStore
from .comfy_client import ComfyClient
from .config import Config
from .gpu_mutex import GpuMutex
from .jobs import ComfyFacade, JobManager, WangPFacade
from .lan_remote import LanRemote
from .lora_library import LoraLibrary
from .mask_tools import MaskError, MattingService, process_canvas
from .metadata import ReversePromptService, backfill_from_metadata
from .model_center import ModelCenter, build_catalog, find_downloaded_model, smoke_test_file
from .night_queue import NightQueue
from .preferences import PreferenceStore
from .gallery import GalleryStore
from .processes import ProcessManager
from .reverse_prompt import ReverseRegistry, polish_prompt
from .security import mask_secret
from .templates import effective_params, get_template, list_templates, required_model_files, template_model_family
from .workflows import build_flux2_gguf_txt2img, build_qwen_image_edit_2511, build_sdxl_txt2img, build_seedvr2_upscale, build_zimage_turbo_txt2img
from .video_post import PostError, VideoPostProcessor, VideoPostQueue
from .vram import GpuMonitor

STATIC_DIR = Path(__file__).resolve().parent / "static"

WANGA_DISCLOSURE = (
    "本工作台使用 WanGP（https://github.com/deepbeepmeep/WanGP）生成视频，采用独立子进程 CLI 调用，"
    "不打包、不嵌入其网页界面；WanGP 遵循 WanGP Community License 2.0。"
    "ComfyUI（GPL-3.0）仅通过官方 HTTP API 调用，本仓库不打包 ComfyUI 与其模型。"
)


class AppContext:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.work_root = Path(self.config.work_root)
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.gpu_monitor = GpuMonitor()
        self.processes = ProcessManager(self.config, self.work_root / "日志")
        self.comfy_client = ComfyClient(self.config.get("comfyui.url", "http://127.0.0.1:8188"))
        self.comfy = ComfyFacade(self.config, self.processes, self.comfy_client, self.gpu_monitor)
        self.wangp = WangPFacade(self.config, log_cb=self.processes.append_log)
        self.gpu_mutex = GpuMutex(required_free_mb=float(self.config.get("gpu.required_free_mb", 6500)), timeout_s=float(self.config.get("gpu.release_timeout_s", 25)), free_mb=lambda: self.gpu_monitor.free_mb())
        self.prefs = PreferenceStore(self.config.data_dir)
        self.gallery = GalleryStore(self.config.output_dir, self.config.data_dir)
        self.jobs = JobManager(self.config, self.comfy, self.wangp, self.gpu_mutex, self.prefs, self.gallery, self.gpu_monitor)
        self.library = prompt_tools.LibraryStore(self.config.data_dir)
        self.models = ModelCenter(self.config)
        self.lan = LanRemote(self.config)
        self.reverse = ReversePromptService(self.config.get("generation.reverse_prompt_cmd", ""))
        self.reverse_registry = ReverseRegistry(self.config)
        self.loras = LoraLibrary(self.config)
        self.storyboards = storyboard.StoryboardStore(self.config.data_dir)
        self.storyboard_runner = storyboard.StoryboardRunner(self.storyboards, self.config, image_fn=self._sb_image, video_fn=self._sb_video)
        self.storyboard_tasks: dict[str, asyncio.Task] = {}
        self.bridge = BridgeState(self.config, self.jobs, self.gallery)
        self.night_queue = NightQueue(self.config.data_dir, run_job=self.run_queue_job, shutdown_enabled=bool(self.config.get("night_queue.shutdown_when_done", False)), shutdown_fn=self.shutdown)
        self._mp_job_map: dict[str, str] = {}
        # ---- v3.0.0 ----
        self.audio_registry = AudioRegistry(self.config)
        self.audio = AudioPipeline(self.config, mutex=self.gpu_mutex, registry=self.audio_registry)
        self.grids = GridStore(self.config.data_dir)
        self.grid_runner = GridMatrixRunner(self.grids, image_fn=self._grid_image, output_dir=self.config.output_dir)
        self.grid_tasks: dict[str, asyncio.Task] = {}
        self.post_queue = VideoPostQueue(self.config.data_dir)
        self.post_queue.processor = VideoPostProcessor(self.config, comfy_caps_fn=self.comfy_caps)
        self.post_processor = self.post_queue.processor
        self.matting = MattingService(self.config, comfy_caps_fn=self.comfy_caps)
        self._caps: dict[str, Any] = {
            "gguf": False,
            "sam3": False,
            "frame_interpolation": False,
            "seedvr2": False,
            "zimage": False,
            "online": False,
            "note": "尚未探测：调用 /api/v2/comfy/capabilities 后用真实结果覆盖",
        }
        # ---- v4.0.0 ----
        self.projects = ProjectStore(self.config.data_dir)
        self.wildcard_store = wildcards.WildcardStore(self.config.data_dir)
        self.backups = BackupCenter(self.config)

    # ---------- v3.0.0：能力探测（同步缓存 + 异步刷新） ----------
    def comfy_caps(self) -> dict:
        return dict(self._caps)

    async def refresh_comfy_caps(self) -> dict:
        caps = {
            "gguf": False,
            "sam3": False,
            "frame_interpolation": False,
            "seedvr2": False,
            "zimage": False,
            "online": False,
            "note": "",
        }
        try:
            fn = getattr(self.comfy, "capabilities", None)
            if fn is not None:
                caps = await fn()
            else:
                caps["note"] = "当前 ComfyUI 门面不支持能力探测（测试替身）"
        except Exception as exc:
            caps["note"] = f"探测失败：{exc}"
        self._caps = caps
        return caps

    async def _grid_image(self, req: dict) -> dict:
        t0 = time.time()
        res = await self._sb_image(req)
        if res.get("ok") and res.get("items"):
            res["path"] = res["items"][0]["path"]
        res["duration_s"] = round(time.time() - t0, 2)
        return res

    # ---------- 模板辅助（供桥接/前端） ----------
    def template_ids(self) -> list[str]:
        return [t["id"] for t in list_templates()]

    def templates_summary(self) -> list[dict]:
        return [{"id": t["id"], "name": t["name"], "engine": t["engine"], "default_aspect": t.get("default_aspect")} for t in list_templates()]

    # ---------- 成片 pipeline 的真实执行器（走 JobManager，未验证，等本机实测） ----------
    async def _sb_image(self, req: dict) -> dict:
        job = self.jobs.submit_image(req)
        while job.status in ("queued", "running", "retrying"):
            await asyncio.sleep(0.15)
        if job.status == "done":
            items = (job.result or {}).get("items") or []
            if items:
                return {"ok": True, "path": items[0]["path"], "items": items, "job_id": job.id}
            return {"ok": False, "error": "出图完成但没有成品文件", "job_id": job.id}
        return {"ok": False, "error": job.error or job.message or "出图失败", "job_id": job.id}

    async def _sb_video(self, req: dict) -> dict:
        job = self.jobs.submit_video(req)
        while job.status in ("queued", "running", "retrying"):
            await asyncio.sleep(0.2)
        if job.status == "done":
            items = (job.result or {}).get("items") or []
            if items:
                return {"ok": True, "path": items[0]["path"], "items": items, "job_id": job.id}
            return {"ok": False, "error": "视频生成完成但没有成品文件", "job_id": job.id}
        return {"ok": False, "error": job.error or job.message or "生视频失败", "job_id": job.id}

    async def run_queue_job(self, payload: dict) -> dict:
        kind = payload.get("kind", "image")
        if kind == "video":
            job = self.jobs.submit_video(payload)
        else:
            job = self.jobs.submit_image(payload)
        while job.status in ("queued", "running", "retrying"):
            await asyncio.sleep(0.2)
        if job.status == "done":
            return {"status": "done", "job_id": job.id, "items": (job.result or {}).get("items")}
        if job.status == "cancelled":
            return {"status": "cancelled", "job_id": job.id}
        raise RuntimeError(job.error or job.message or "任务失败")

    async def shutdown(self) -> None:
        for t in list(self.storyboard_tasks.values()):
            t.cancel()
        self.storyboard_tasks.clear()
        for t in list(getattr(self, "grid_tasks", {}).values()):
            t.cancel()
        if getattr(self, "grid_tasks", None):
            self.grid_tasks.clear()
        try:
            await self.jobs.shutdown()
        except Exception:
            pass
        try:
            self.processes.shutdown()
        except Exception:
            pass
        try:
            await self.comfy_client.aclose()
        except Exception:
            pass


def create_app(config: Config | None = None, ctx: AppContext | None = None) -> FastAPI:
    app = FastAPI(title="低显存 AI 工作台", version=__version__)
    context = ctx or AppContext(config)
    app.state.ctx = context

    # ---------------- LAN 鉴权中间件 ----------------
    @app.middleware("http")
    async def lan_auth(request: Request, call_next):
        path = request.url.path
        # 本机桥接有自己的一套鉴权（回环来源 + Bearer Token + 限流），不走局域网密码
        if path.startswith("/api/v2/bridge"):
            return await call_next(request)
        host = request.client.host if request.client else "127.0.0.1"
        if path.startswith("/api") and path not in ("/api/remote/login",) and not path.startswith("/api/remote/"):
            token = request.headers.get("X-Remote-Token") or request.cookies.get("lv_token") or request.query_params.get("token")
            if not context.lan.is_authorized(host, token):
                return JSONResponse({"detail": "需要局域网访问密码（手机遥控默认关闭；本机 127.0.0.1 不受限制）"}, status_code=401)
        return await call_next(request)

    # ---------------- 媒体路径白名单（所有接文件路径的接口共用） ----------------
    def _media_roots() -> list[Path]:
        roots: list[Path] = []
        for getter in ("output_dir", "data_dir", "temp_dir"):
            try:
                roots.append(Path(getattr(context.config, getter)))
            except Exception:
                pass
        return roots

    def _media_path_ok(p: Path | str) -> bool:
        """路径（解析符号链接后）必须落在成品/数据/临时目录内。"""
        try:
            target = Path(p).resolve()
        except Exception:
            return False
        for root in _media_roots():
            try:
                rp = root.resolve()
                if target == rp or rp in target.parents:
                    return True
            except Exception:
                continue
        return False

    def _require_media_path(p: str, label: str, *, must_exist: bool = False) -> Path:
        """校验接收文件路径的接口参数（防越界读/写）。返回合法 Path，否则抛 400/403。"""
        raw = str(p or "").strip()
        if not raw:
            raise HTTPException(400, f"需要 {label}")
        path = Path(raw)
        if must_exist and not path.is_file():
            raise HTTPException(400, f"{label} 文件不存在：{raw}")
        if not _media_path_ok(path):
            raise HTTPException(403, f"{label} 只能位于工作台的成品 / 数据 / 临时目录内：{raw}")
        return path

    # ---------------- 基础 ----------------
    @app.get("/api/health")
    async def health():
        return {"ok": True, "version": __version__, "app": "低显存 AI 工作台", "unverified": "涉及本机 GPU/ComfyUI/WanGP 的真实运行路径均未验证，等本机实测"}

    @app.get("/api/about")
    async def about():
        return {
            "app": "低显存 AI 工作台",
            "version": __version__,
            "license": "MIT（本工作台代码）；第三方组件各自遵循其许可证",
            "wangp_disclosure": WANGA_DISCLOSURE,
            "not_bundled": "本仓库不打包 ComfyUI、WanGP、任何模型权重；也不预下载大模型",
            "unverified": True,
        }

    @app.get("/api/config")
    async def get_config():
        return context.config.public_dict()

    @app.post("/api/config")
    async def update_config(payload: dict):
        patch = payload.get("patch", payload) if isinstance(payload, dict) else {}
        context.config.update(patch)
        # 同步一些运行时组件
        context.comfy_client.base_url = str(context.config.get("comfyui.url", "http://127.0.0.1:8188")).rstrip("/")
        context.night_queue.shutdown_enabled = bool(context.config.get("night_queue.shutdown_when_done", False))
        context.reverse_registry.configure_external(str(context.config.get("generation.reverse_prompt_cmd", "") or ""))
        return context.config.public_dict()

    @app.get("/api/status")
    async def status():
        gpu = context.gpu_monitor.query()
        services = {n: context.processes.status(n) for n in ("comfyui", "wangp")}
        active = [j.to_dict(full=False) for j in context.jobs.jobs.values() if j.status in ("queued", "running", "retrying")]
        return {
            "services": services,
            "gpu": gpu,
            "mutex": {"current": context.gpu_mutex.current, "history": context.gpu_mutex.history[-8:]},
            "active_jobs": active,
            "lan": context.lan.status(),
            "bridge": {"enabled": context.bridge.enabled, "loopback_only": True},
            "comfy_url": context.config.get("comfyui.url", "http://127.0.0.1:8188"),
            "unverified": True,
        }

    # ---------------- 服务启停 / 日志 ----------------
    @app.post("/api/services/{name}/start")
    async def service_start(name: str):
        if name not in ("comfyui", "wangp"):
            raise HTTPException(404, "没有这个服务")
        return await asyncio.to_thread(context.processes.start, name)

    @app.post("/api/services/{name}/stop")
    async def service_stop(name: str):
        if name not in ("comfyui", "wangp"):
            raise HTTPException(404, "没有这个服务")
        if name == "wangp":
            context.jobs.cancel_video_jobs()
        return await asyncio.to_thread(context.processes.stop, name)

    @app.post("/api/comfy/free")
    async def comfy_free():
        try:
            await context.comfy_client.free(True, True)
            return {"ok": True, "message": "已调用 ComfyUI /free 卸载模型并释放显存"}
        except Exception as exc:
            raise HTTPException(502, f"调用 ComfyUI /free 失败：{exc}")

    @app.get("/api/comfy/stats")
    async def comfy_stats():
        try:
            return await context.comfy_client.system_stats()
        except Exception as exc:
            raise HTTPException(502, f"ComfyUI 未连接：{exc}")

    @app.get("/api/logs/{name}")
    async def get_logs(name: str, since: float = 0.0, limit: int = 300):
        if name not in ("comfyui", "wangp"):
            raise HTTPException(404, "没有这个日志")
        return {"name": name, "entries": context.processes.get_logs(name, since=since, limit=limit)}

    @app.post("/api/logs/translate")
    async def translate_log(payload: dict):
        text = payload.get("text", "")
        return {"summary": error_translator.summarize(text), "hits": [t.to_dict() for t in error_translator.translate_text(text)]}

    # ---------------- 模板 / 提示词 ----------------
    @app.get("/api/templates")
    async def templates():
        out = []
        for t in list_templates():
            pref = context.prefs.get_preferred(t["id"])
            family = template_model_family(t, context.config)
            out.append(
                {
                    **t,
                    "model_family": family,
                    "required_models": required_model_files(t, context.config),
                    "preferred": pref,
                    "effective_default": effective_params(t, pref, family=family),
                    "stats": context.prefs.run_stats_summary("image", t["id"]),
                }
            )
        return {"templates": out, "video_model": context.config.get("video")}

    @app.post("/api/prompts/translate")
    async def translate_prompt(payload: dict):
        text = payload.get("text", "")
        online = bool(context.config.get("generation.online_translate", False)) and bool(payload.get("online", False))
        return prompt_tools.zh_to_en(text, online=online)

    # ---------------- 生成任务 ----------------
    @app.post("/api/image/generate")
    async def image_generate(payload: dict):
        if not (payload.get("prompt") or "").strip():
            raise HTTPException(400, "请写提示词")
        job = context.jobs.submit_image(payload)
        return job.to_dict(full=False)

    @app.post("/api/video/generate")
    async def video_generate(payload: dict):
        if not (payload.get("prompt") or "").strip():
            raise HTTPException(400, "请写视频提示词")
        job = context.jobs.submit_video(payload)
        return job.to_dict(full=False)

    @app.get("/api/jobs")
    async def jobs_list():
        return {"jobs": context.jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    async def job_detail(job_id: str):
        job = context.jobs.get_job(job_id)
        if not job:
            raise HTTPException(404, "找不到任务")
        return job.to_dict(full=True)

    @app.post("/api/jobs/{job_id}/cancel")
    async def job_cancel(job_id: str):
        ok = context.jobs.cancel_job(job_id)
        return {"ok": ok}

    # ---------------- 偏好 / 自动调教 ----------------
    @app.get("/api/preferences")
    async def preferences():
        return {"styles": context.prefs.data.get("styles", {}), "ab_history": context.prefs.data.get("ab_history", [])[-10:]}

    @app.post("/api/preferences/{style_id}/clear")
    async def clear_pref(style_id: str):
        context.prefs.clear_preferred(style_id)
        return {"ok": True}

    @app.post("/api/ab/choose")
    async def ab_choose(payload: dict):
        try:
            return context.prefs.record_ab_choice(payload.get("style_id", "realistic"), payload.get("candidates") or [], int(payload.get("winner_index", 0)))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # ---------------- 提示词库 / 角色卡 ----------------
    @app.get("/api/library/prompts")
    async def lib_prompts(favorite: bool = False, q: str = ""):
        return {"items": context.library.list_prompts(favorite_only=favorite, query=q)}

    @app.post("/api/library/prompts")
    async def lib_prompts_add(payload: dict):
        return context.library.add_prompt(payload.get("text", ""), payload.get("title", ""), payload.get("tags") or [], bool(payload.get("favorite", False)), payload.get("style", ""))

    @app.post("/api/library/prompts/{pid}/favorite")
    async def lib_prompts_fav(pid: str):
        r = context.library.toggle_favorite(pid)
        if not r:
            raise HTTPException(404, "找不到这条提示词")
        return r

    @app.delete("/api/library/prompts/{pid}")
    async def lib_prompts_del(pid: str):
        return {"ok": context.library.delete_prompt(pid)}

    # 内置 32 张全链路提示词卡片（代码内只读数据 + library.json 里的收藏 id；全新空数据目录也非空）
    @app.get("/api/library/cards")
    async def lib_cards(cat: str = "", q: str = "", favorite: bool = False):
        try:
            items = context.library.list_builtin_cards(cat or None, q or None, favorite_only=favorite)
        except KeyError as exc:
            raise HTTPException(400, str(exc))
        summary = prompt_cards.summary()
        return {
            "ok": True,
            "summary": summary,
            "categories": summary["categories"],
            "total": summary["total"],
            "filtered": len(items),
            "favorites": len(context.library.card_favorites()),
            "items": items,
            "builtin": True,
            "readonly": True,
        }

    @app.get("/api/library/cards/{card_id}")
    async def lib_card_detail(card_id: str):
        try:
            card = prompt_cards.get_card(card_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        card["favorite"] = context.library.is_card_favorite(card_id)
        card["builtin"] = True
        return {"ok": True, "card": card, "builtin": True}

    @app.post("/api/library/cards/{card_id}/favorite")
    async def lib_cards_fav(card_id: str):
        try:
            card = context.library.toggle_card_favorite(card_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "card": card, "favorite": card["favorite"], "favorites": len(context.library.card_favorites())}

    @app.get("/api/library/characters")
    async def lib_chars():
        return {"items": context.library.list_characters()}

    @app.post("/api/library/characters")
    async def lib_chars_add(payload: dict):
        return context.library.add_character(payload.get("name", "角色"), payload.get("appearance", ""), payload.get("outfit", ""), payload.get("personality", ""), payload.get("prompt_en", ""), payload.get("negative", ""))

    @app.delete("/api/library/characters/{cid}")
    async def lib_chars_del(cid: str):
        return {"ok": context.library.delete_character(cid)}

    # ---------------- 拖图复刻 / 反推 ----------------
    @app.post("/api/metadata/inspect")
    async def metadata_inspect(payload: dict):
        b64 = payload.get("image_b64", "")
        if not b64:
            raise HTTPException(400, "请上传图片")
        data = base64.b64decode(b64.split(",", 1)[1] if b64.startswith("data:") else b64)
        res = backfill_from_metadata(data)
        res["note"] = "已从图片读取内置元数据并回填参数；缺失模型请到「模型中心」搜索下载（需你确认）"
        return res

    @app.post("/api/reverse")
    async def reverse_prompt(payload: dict):
        """兼容 v0.1 路径：内部转给 v2 可插拔反推注册表（未装权重则降级到元数据读取）。"""
        if not payload.get("image_b64"):
            return context.reverse_registry.status()
        data = base64.b64decode(_strip_data_url(payload["image_b64"]))
        return context.reverse_registry.reverse(data, backend=payload.get("backend") or "auto", options={k: payload.get(k) for k in ("threshold", "include_character", "max_tags", "task") if payload.get(k) is not None})

    # ================= v2.0.0 新接口 =================
    # ---------------- 离线反推 / 提示词润色 ----------------
    @app.get("/api/v2/reverse/backends")
    async def v2_reverse_backends():
        return context.reverse_registry.status()

    @app.post("/api/v2/reverse")
    async def v2_reverse(payload: dict):
        b64 = payload.get("image_b64") or ""
        if not b64:
            raise HTTPException(400, "请上传图片（image_b64）")
        try:
            data = base64.b64decode(_strip_data_url(b64))
        except Exception:
            raise HTTPException(400, "image_b64 不是合法的 base64 图片")
        if not data:
            raise HTTPException(400, "图片为空")
        opts = {k: payload.get(k) for k in ("threshold", "include_character", "max_tags", "task") if payload.get(k) is not None}
        return context.reverse_registry.reverse(data, backend=payload.get("backend") or "auto", options=opts)

    @app.post("/api/v2/reverse/polish")
    async def v2_reverse_polish(payload: dict):
        text = str(payload.get("text") or "")
        if not text.strip():
            raise HTTPException(400, "请提供要润色的提示词")
        style = str(payload.get("style") or payload.get("style_id") or "")
        add_q = bool(payload.get("add_quality", True))
        return polish_prompt(text, style=style, add_quality=add_q)

    # ---------------- LoRA 视觉卡片库 ----------------
    @app.get("/api/v2/loras")
    async def v2_loras(q: str = "", arch: str = "", category: str = "", favorite: bool = False):
        res = await asyncio.to_thread(context.loras.scan)
        items = res["items"]
        qq = (q or "").strip().lower()
        if qq:
            items = [c for c in items if qq in json.dumps({k: c.get(k) for k in ("name", "filename", "rel_path", "triggers", "category", "notes", "architecture_label", "civitai_description")}, ensure_ascii=False).lower()]
        if arch:
            items = [c for c in items if c.get("architecture") == arch]
        if category:
            items = [c for c in items if c.get("category") == category]
        if favorite:
            items = [c for c in items if c.get("favorite")]
        return {"items": items, "count": len(items), "loras_dir": res["loras_dir"], "exists": res["exists"], "note": res["note"], "errors": res["errors"], "unverified": True}

    @app.post("/api/v2/loras/rescan")
    async def v2_loras_rescan():
        res = await asyncio.to_thread(context.loras.scan, force=True)
        return {"items": res["items"], "count": res["count"], "loras_dir": res["loras_dir"], "exists": res["exists"], "note": res["note"]}

    @app.post("/api/v2/loras/validate-stack")
    async def v2_loras_validate(payload: dict):
        loras = payload.get("loras") or []
        engine = str(payload.get("engine") or payload.get("template_id") or "")
        if engine in context.template_ids():
            engine = get_template(engine)["engine"]
        if engine not in ("sdxl", "flux2_klein"):
            raise HTTPException(400, "engine 只能是 sdxl / flux2_klein（或对应模板 id）")
        return await asyncio.to_thread(context.loras.validate_stack, loras, engine)

    @app.get("/api/v2/loras/{lid}")
    async def v2_lora_card(lid: str):
        card = await asyncio.to_thread(context.loras.get_card, lid)
        if not card:
            raise HTTPException(404, "找不到这张 LoRA 卡片（先扫描）")
        return card

    @app.post("/api/v2/loras/{lid}/prefs")
    async def v2_lora_prefs(lid: str, payload: dict):
        card = await asyncio.to_thread(context.loras.update_prefs, lid, payload or {})
        if not card:
            raise HTTPException(404, "找不到这张 LoRA 卡片")
        return card

    @app.get("/api/v2/loras/{lid}/preview")
    async def v2_lora_preview(lid: str):
        p = await asyncio.to_thread(context.loras.preview_file, lid)
        if not p:
            raise HTTPException(404, "这张 LoRA 没有缩略图")
        return FileResponse(str(p))

    # ---------------- 成片（Storyboard） ----------------
    def _project_or_404(pid: str) -> dict:
        proj = context.storyboards.load(pid)
        if not proj:
            raise HTTPException(404, "找不到这个成片工程")
        return proj

    @app.post("/api/v2/storyboard/split")
    async def v2_sb_split(payload: dict):
        script = str(payload.get("script") or "")
        if not script.strip():
            raise HTTPException(400, "请先写一句创意或脚本")
        max_shots = max(1, min(12, int(payload.get("max_shots") or context.config.get("storyboard.max_shots", 8))))
        base_seed = int(payload.get("base_seed") or 100001)
        scenes = storyboard.split_script(script, max_shots=max_shots, base_seed=base_seed)
        return {"scenes": scenes, "count": len(scenes), "method": "rule", "note": "规则拆镜（纯离线）：每行一镜；单段按句/逗号合并；可手动编辑后再生成", "unverified": True}

    @app.get("/api/v2/storyboard/projects")
    async def v2_sb_projects():
        return {"items": context.storyboards.list(), "output_dir": str(context.config.output_dir), "unverified": True}

    @app.post("/api/v2/storyboard/projects")
    async def v2_sb_create(payload: dict):
        script = str(payload.get("script") or "")
        if not script.strip():
            raise HTTPException(400, "请先写一句创意或脚本")
        max_shots = max(1, min(12, int(payload.get("max_shots") or context.config.get("storyboard.max_shots", 8))))
        proj = storyboard.new_project(
            title=str(payload.get("title") or "未命名短片"),
            script=script,
            style_id=str(payload.get("style_id") or context.config.get("storyboard.default_style", "cinematic")),
            aspect=str(payload.get("aspect") or "16:9"),
            character=payload.get("character") if isinstance(payload.get("character"), dict) else None,
            max_shots=max_shots,
            video=payload.get("video") if isinstance(payload.get("video"), dict) else None,
        )
        if payload.get("loras"):
            proj["loras"] = payload["loras"]
        wm = str(payload.get("wildcard_mode") or "off").strip().lower()
        proj["wildcard_mode"] = wm if wm in ("off", "random", "sequential", "cartesian") else "off"
        if isinstance(payload.get("wildcard_vars"), dict):
            proj["wildcard_vars"] = {str(k)[:40]: (v if isinstance(v, list) else str(v)) for k, v in payload["wildcard_vars"].items() if str(k).strip()}
        if isinstance(payload.get("wildcards"), dict):
            wc: dict[str, list[str]] = {}
            for k, v in payload["wildcards"].items():
                vals = [str(x).strip() for x in (v if isinstance(v, list) else str(v).splitlines()) if str(x).strip()]
                if str(k).strip() and vals:
                    wc[str(k).strip()[:40]] = vals[:500]
            proj["wildcards"] = wc
        context.storyboards.save(proj)
        # 多项目工作区：有当前项目就自动归档到这个项目下（纯元数据关联，不动文件）
        try:
            active = context.projects.active_id()
            if active:
                context.projects.bind_storyboard(active, proj["id"])
        except Exception:
            pass
        return proj

    @app.get("/api/v2/storyboard/projects/{pid}")
    async def v2_sb_get(pid: str):
        return _project_or_404(pid)

    @app.delete("/api/v2/storyboard/projects/{pid}")
    async def v2_sb_delete(pid: str):
        _project_or_404(pid)
        return {"ok": context.storyboards.delete(pid)}

    @app.put("/api/v2/storyboard/projects/{pid}")
    async def v2_sb_update(pid: str, payload: dict):
        _project_or_404(pid)
        res = context.storyboard_runner.update_project(pid, payload or {})
        if not res.get("ok"):
            raise HTTPException(400, res.get("error"))
        return res["project"]

    @app.put("/api/v2/storyboard/projects/{pid}/scenes/{sid}")
    async def v2_sb_scene_update(pid: str, sid: str, payload: dict):
        _project_or_404(pid)
        res = context.storyboard_runner.update_scene(pid, sid, payload or {})
        if not res.get("ok"):
            raise HTTPException(404, res.get("error"))
        return res["scene"]

    @app.post("/api/v2/storyboard/projects/{pid}/reorder")
    async def v2_sb_reorder(pid: str, payload: dict):
        _project_or_404(pid)
        order = payload.get("order") or []
        if not isinstance(order, list):
            raise HTTPException(400, "order 必须是镜头 id 列表")
        res = context.storyboard_runner.reorder(pid, order)
        if not res.get("ok"):
            raise HTTPException(400, res.get("error"))
        return res["project"]

    @app.post("/api/v2/storyboard/projects/{pid}/run")
    async def v2_sb_run(pid: str, payload: dict | None = None):
        _project_or_404(pid)
        payload = payload or {}
        scene_ids = payload.get("scene_ids") or None
        if payload.get("wait"):
            return await context.storyboard_runner.run(pid, scene_ids=scene_ids)
        if pid in context.storyboard_runner.running:
            raise HTTPException(409, "该工程正在运行")
        task = asyncio.create_task(context.storyboard_runner.run(pid, scene_ids=scene_ids))
        context.storyboard_tasks[pid] = task
        return {"started": True, "project_id": pid, "note": "后台逐镜运行中：出首帧图 → 图生视频；轮询 GET /api/v2/storyboard/projects/{id} 看进度"}

    @app.post("/api/v2/storyboard/projects/{pid}/stop")
    async def v2_sb_stop(pid: str):
        _project_or_404(pid)
        context.storyboard_runner.stop(pid)
        return {"ok": True, "note": "已请求停止：当前镜头跑完后暂停，已完成的镜头保留（断点续跑）"}

    @app.post("/api/v2/storyboard/projects/{pid}/reroll")
    async def v2_sb_reroll(pid: str, payload: dict):
        _project_or_404(pid)
        sid = str(payload.get("scene_id") or "")
        if not sid:
            raise HTTPException(400, "需要 scene_id")
        if payload.get("wait"):
            return await context.storyboard_runner.reroll_scene(pid, sid)
        if pid in context.storyboard_runner.running:
            raise HTTPException(409, "该工程正在运行")
        task = asyncio.create_task(context.storyboard_runner.reroll_scene(pid, sid))
        context.storyboard_tasks[pid] = task
        return {"started": True, "scene_id": sid}

    @app.post("/api/v2/storyboard/projects/{pid}/assemble")
    async def v2_sb_assemble(pid: str):
        _project_or_404(pid)
        res = await asyncio.to_thread(context.storyboard_runner.assemble, pid)
        return res

    @app.get("/api/v2/storyboard/projects/{pid}/export")
    async def v2_sb_export(pid: str):
        _project_or_404(pid)
        exported = context.storyboards.export(pid)
        resp = JSONResponse(exported)
        safe_pid = "".join(ch for ch in pid if ch.isalnum() or ch in "_-") or "project"
        resp.headers["Content-Disposition"] = f'attachment; filename="storyboard_{safe_pid}.json"'
        return resp

    @app.get("/api/v2/storyboard/file")
    async def v2_sb_file(path: str):
        if not context.gallery.path_is_inside_output(path):
            raise HTTPException(403, "只能读取成品目录内的文件")
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(str(p))

    # ---------------- 实验性开关 ----------------
    @app.get("/api/v2/experimental")
    async def v2_experimental_get():
        return {"items": experimental.catalog(context.config), "note": "默认全部关闭；只记录配置与风险说明，不会自动安装或改工作流。未验证，等本机实测。"}

    @app.post("/api/v2/experimental")
    async def v2_experimental_set(payload: dict):
        sid = str(payload.get("id") or "")
        try:
            item = experimental.set_switch(context.config, sid, bool(payload.get("enabled", False)))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True, "item": item}

    # ---------------- 下载后冒烟测试（按文件名找已下载模型） ----------------
    @app.post("/api/v2/models/smoke")
    async def v2_model_smoke(payload: dict):
        filename = Path(str(payload.get("filename") or "")).name
        if not filename:
            raise HTTPException(400, "需要 filename")
        model_type = str(payload.get("model_type") or "")
        p = find_downloaded_model(context.config, filename, model_type)
        if not p:
            raise HTTPException(404, f"在模型目录里没找到 {filename}")
        res = await asyncio.to_thread(smoke_test_file, p, filename)
        res["path"] = str(p)
        # 若 ComfyUI 在线，再核对它是否认得这个模型文件（能力检测，非必需）
        try:
            if await context.comfy_client.is_alive():
                res["comfy_online"] = True
        except Exception:
            res["comfy_online"] = False
        return res

    @app.post("/api/doctor/rollback-env")
    async def doctor_rollback_env(payload: dict):
        try:
            return doctor.restore_env_command(str(payload.get("backup_id") or ""), context.config)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    # ---------------- 模型中心 ----------------
    @app.get("/api/catalog")
    async def catalog():
        return {"items": build_catalog(context.config), "note": "大模型一律不预下载；等你确认后再下。HF 镜像域名不发送 HF Token。"}

    @app.get("/api/models/search")
    async def models_search(source: str = "hf", q: str = "", limit: int = 12):
        try:
            if source == "civitai":
                return {"source": source, "items": await asyncio.to_thread(context.models.search_civitai, q, limit)}
            return {"source": "hf", "items": await asyncio.to_thread(context.models.search_hf, q, limit), "endpoint": context.config.hf_endpoint}
        except Exception as exc:
            raise HTTPException(502, str(exc))

    @app.get("/api/models/hf-files")
    async def hf_files(repo: str):
        try:
            return {"repo": repo, "files": await asyncio.to_thread(context.models.hf_model_files, repo)}
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(502, f"读取 Hugging Face 仓库文件列表失败：{exc}")

    @app.post("/api/models/download")
    async def models_download(payload: dict):
        url = payload.get("url", "")
        filename = payload.get("filename", "")
        if not url or not filename:
            raise HTTPException(400, "需要 url 和 filename")
        try:
            return context.models.start_download(
                url=url,
                filename=filename,
                model_type=payload.get("model_type", "checkpoint"),
                expected_sha256=payload.get("expected_sha256", ""),
                size_bytes=int(payload.get("size_bytes") or 0),
                allow_risky=bool(payload.get("allow_risky", False)),
            )
        except Exception as exc:
            # PickleBlockedError 等给出 400 + 中文警告
            status = 409 if "pickle" in type(exc).__name__.lower() else 400
            return JSONResponse({"detail": str(exc), "requires_confirmation": "pickle" in type(exc).__name__.lower()}, status_code=status)

    @app.get("/api/models/downloads")
    async def models_downloads():
        return {"items": context.models.list_downloads()}

    @app.post("/api/models/downloads/{task_id}/cancel")
    async def models_download_cancel(task_id: str):
        return {"ok": context.models.cancel_download(task_id)}

    # ---------------- 画廊（v4.0.0：多维检索 + 分页 + 项目隔离标注） ----------------
    @app.get("/api/gallery")
    async def gallery(
        kind: str = "",
        style: str = "",
        favorite: bool = False,
        q: str = "",
        tag: str = "",
        rating_min: int = 0,
        model: str = "",
        template: str = "",
        date_from: str = "",
        date_to: str = "",
        sort: str = "newest",
        page: int = 1,
        per_page: int = 48,
        project_id: str = "",
    ):
        pid = (project_id or context.projects.active_id()) if project_id != "__global__" else ""
        annotations = context.projects.gallery_annotations(pid) if pid else None
        res = context.gallery.search_items(
            kind=kind or None,
            style=style or None,
            favorite_only=favorite,
            query=q,
            tag=tag,
            rating_min=rating_min,
            model=model,
            template=template,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            page=page,
            per_page=per_page,
            annotations=annotations,
        )
        res["output_dir"] = str(context.gallery.output_dir)
        res["project_id"] = pid
        res["project_name"] = (context.projects.get(pid) or {}).get("name", "") if pid else ""
        return res

    @app.post("/api/gallery/{item_id}/meta")
    async def gallery_meta_set(item_id: str, payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        pid = "" if payload.get("global") else str(payload.get("project_id") or context.projects.active_id() or "")
        present = {k: payload[k] for k in ("tags", "rating", "note") if k in payload}
        if not present:
            raise HTTPException(400, "至少提供 tags / rating / note 之一")
        try:
            if pid:
                meta = context.projects.set_gallery_meta(pid, item_id, patch_present=present)
            else:
                meta = context.gallery.set_meta(item_id, patch_present=present)
        except (ProjectError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        return {"id": item_id, "meta": meta, "project_id": pid}

    @app.post("/api/gallery/{item_id}/favorite")
    async def gallery_fav(item_id: str):
        return {"id": item_id, "favorite": context.gallery.toggle_favorite(item_id)}

    @app.get("/api/gallery/file")
    async def gallery_file(path: str):
        if not context.gallery.path_is_inside_output(path):
            raise HTTPException(403, "只能读取成品目录内的文件")
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(str(p))

    @app.get("/api/gallery/compare")
    async def gallery_compare(a: str, b: str):
        try:
            return context.gallery.compare(a, b)
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    # ---------------- 夜间队列 ----------------
    @app.get("/api/queue")
    async def queue_get():
        return {"items": context.night_queue.list(), "running": context.night_queue.running, "shutdown_when_done": context.night_queue.shutdown_enabled, "last_report": context.night_queue.last_report}

    @app.post("/api/queue/add")
    async def queue_add(payload: dict):
        return context.night_queue.add(payload)

    @app.post("/api/queue/start")
    async def queue_start():
        if context.night_queue.running:
            raise HTTPException(409, "队列正在运行")
        context.night_queue.shutdown_enabled = bool(context.config.get("night_queue.shutdown_when_done", False))
        asyncio.create_task(context.night_queue.process_all())
        return {"ok": True}

    @app.post("/api/queue/stop")
    async def queue_stop():
        context.night_queue.stop()
        return {"ok": True}

    @app.post("/api/queue/cancel_pending")
    async def queue_cancel():
        return {"cancelled": context.night_queue.cancel_pending()}

    @app.post("/api/queue/clear_finished")
    async def queue_clear():
        return {"removed": context.night_queue.clear_finished()}

    # ---------------- 手机遥控 ----------------
    @app.get("/api/lan/status")
    async def lan_status():
        return context.lan.status()

    @app.post("/api/lan/enable")
    async def lan_enable(payload: dict):
        try:
            return context.lan.enable(payload.get("password") if payload else None)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/lan/disable")
    async def lan_disable():
        return context.lan.disable()

    @app.post("/api/remote/login")
    async def remote_login(payload: dict):
        try:
            r = context.lan.login(payload.get("password", ""))
        except ValueError as exc:
            raise HTTPException(401, str(exc))
        resp = JSONResponse({"ok": True, "token": r["token"], "expires_in": r["expires_in"]})
        resp.set_cookie("lv_token", r["token"], max_age=r["expires_in"], httponly=True, samesite="lax")
        return resp

    # ---------------- 环境医生 ----------------
    @app.get("/api/doctor")
    async def doctor_get():
        checks = await asyncio.to_thread(doctor.run_checks, context.config)
        fixes = doctor.plan_fixes(checks, context.config)
        return {"checks": checks, "fixes": fixes, "backups": doctor.list_backups(context.config), "unverified": True}

    @app.post("/api/doctor/fix")
    async def doctor_fix(payload: dict):
        ids = payload.get("ids") or []
        if not payload.get("apply"):
            checks = await asyncio.to_thread(doctor.run_checks, context.config)
            return {"plan": [f for f in doctor.plan_fixes(checks, context.config) if f["id"] in ids], "applied": False, "note": "先列明改动；确认后带 apply=true 再调用"}
        res = await asyncio.to_thread(doctor.apply_fixes, context.config, ids, None)
        return {"applied": True, "manifest": res}

    @app.post("/api/doctor/rollback")
    async def doctor_rollback(payload: dict):
        try:
            return doctor.rollback(context.config, payload.get("backup_id", ""))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/doctor/diagnostics")
    async def doctor_diagnostics():
        checks = await asyncio.to_thread(doctor.run_checks, context.config)
        inv = await asyncio.to_thread(doctor.scan_models, context.config.comfy_models_dir())
        bundle = doctor.build_diagnostic_bundle(context.config, checks, inv)
        bundle["gpus"] = context.gpu_monitor.query().get("gpus", [])
        resp = JSONResponse(bundle)
        resp.headers["Content-Disposition"] = 'attachment; filename="lowvram_studio_diagnostics.json"'
        return resp

    @app.get("/api/doctor/update-plan")
    async def doctor_update_plan(component: str):
        try:
            return doctor.plan_update(context.config, component)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/doctor/update")
    async def doctor_update(payload: dict):
        try:
            return await asyncio.to_thread(doctor.run_component_update, context.config, payload.get("component", "comfyui"))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # ================= v3.0.0：能力 / 配音 / 配乐 / 矩阵 / 后处理 / 抠图 / 向导 / 统计 =================
    @app.get("/api/v2/comfy/capabilities")
    async def v2_comfy_caps(refresh: bool = True):
        caps = await context.refresh_comfy_caps() if refresh else context.comfy_caps()
        return {
            "caps": caps,
            "meaning": {
                "gguf": "ComfyUI-GGUF 的 UnetLoaderGGUF（FLUX.2 klein GGUF 需要）",
                "sam3": "SAM3_Detect（ComfyUI ≥ v0.20.0 原生抠图）",
                "frame_interpolation": "FrameInterpolate（ComfyUI ≥ v0.20.1 原生补帧）",
                "seedvr2": "SeedVR2Preprocess（显示名 Pre-Process SeedVR2 Input；ComfyUI ≥ v0.28.0 原生视频放大）",
                "zimage": "ModelSamplingAuraFlow（Z-Image Turbo 必需）",
            },
            "unverified": True,
        }

    @app.post("/api/v2/workflows/preview")
    async def v2_workflow_preview(payload: dict):
        engine = str(payload.get("engine") or "").strip()
        p = payload.get("params") or {}
        try:
            if engine == "flux2_gguf":
                wf = build_flux2_gguf_txt2img(
                    unet_gguf=str(p.get("unet") or p.get("unet_gguf") or "flux-2-klein-4b-Q4_K_M.gguf"),
                    clip=str(p.get("clip") or "qwen_3_4b.safetensors"),
                    vae=str(p.get("vae") or "flux2-vae.safetensors"),
                    prompt=str(p.get("prompt") or ""),
                    width=int(p.get("width") or 832),
                    height=int(p.get("height") or 1216),
                    seed=int(p.get("seed") or 0),
                    steps=int(p.get("steps") or 4),
                    cfg=float(p.get("cfg") or 1.0),
                    clip_gguf=bool(p.get("clip_gguf")),
                )
            elif engine == "zimage_turbo":
                wf = build_zimage_turbo_txt2img(
                    unet=str(p.get("unet") or "z_image_turbo_nvfp4.safetensors"),
                    clip=str(p.get("clip") or "qwen_3_4b_fp8_mixed.safetensors"),
                    vae=str(p.get("vae") or "ae.safetensors"),
                    prompt=str(p.get("prompt") or ""),
                    width=int(p.get("width") or 1024),
                    height=int(p.get("height") or 1024),
                    seed=int(p.get("seed") or 0),
                )
            elif engine == "sdxl":  # 旧版兼容（v4.3.0 起默认模板不再推荐 SDXL）
                wf = build_sdxl_txt2img(
                    checkpoint=str(p.get("checkpoint") or "sd_xl_base_1.0.safetensors"),
                    prompt=str(p.get("prompt") or ""),
                    negative=str(p.get("negative") or ""),
                    width=int(p.get("width") or 832),
                    height=int(p.get("height") or 1216),
                    seed=int(p.get("seed") or 0),
                    steps=int(p.get("steps") or 24),
                    cfg=float(p.get("cfg") or 6.0),
                    sampler=str(p.get("sampler") or "dpmpp_2m"),
                    scheduler=str(p.get("scheduler") or "karras"),
                )
            elif engine == "qwen_image_edit_2511":
                wf = build_qwen_image_edit_2511(
                    unet_gguf=str(p.get("unet") or p.get("unet_gguf") or "qwen-image-edit-2511-Q4_K_M.gguf"),
                    clip=str(p.get("clip") or "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
                    vae=str(p.get("vae") or "qwen_image_vae.safetensors"),
                    image_name=str(p.get("image") or p.get("image_name") or "input.png"),
                    prompt=str(p.get("prompt") or ""),
                    negative=str(p.get("negative") or ""),
                    seed=int(p.get("seed") or 0),
                    steps=p.get("steps"),
                    cfg=p.get("cfg"),
                    extra_images=p.get("extra_images") if isinstance(p.get("extra_images"), list) else None,
                )
            elif engine == "seedvr2_3b":
                wf = build_seedvr2_upscale(
                    video_file=str(p.get("video") or p.get("video_file") or "input.mp4"),
                    unet=str(p.get("unet") or "seedvr2_3b_int8_convrot.safetensors"),
                    vae=str(p.get("vae") or "seedvr2_ema_vae_fp16.safetensors"),
                    seed=int(p.get("seed") or 0),
                    scale_multiplier=int(p.get("scale_multiplier") or 2),
                    chunking_mode=str(p.get("chunking_mode") or "auto"),
                    frames_per_chunk=p.get("frames_per_chunk"),
                    color_correction_method=p.get("color_correction_method"),
                )
            else:
                raise HTTPException(400, "engine 只能是 flux2_gguf / zimage_turbo / sdxl（兼容） / qwen_image_edit_2511 / seedvr2_3b")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(400, f"构造工作流失败：{exc}")
        return {
            "engine": engine,
            "workflow": wf,
            "nodes": sorted({n["class_type"] for n in wf.values()}),
            "unverified": "工作流结构按官方节点名/参数名构造，未在真实 ComfyUI 执行；等本机实测",
        }

    # ---------------- v4.3.0：提示词卡片（只读） / 新模型预设总览 ----------------
    @app.get("/api/v2/prompt-cards")
    async def v43_prompt_cards(cat: str = "", q: str = ""):
        try:
            items = prompt_cards.list_cards(cat or None, q or None)
        except KeyError as exc:
            raise HTTPException(400, str(exc))
        return {
            "ok": True,
            "summary": prompt_cards.summary(),
            "items": items,
            "filtered": len(items),
            "readonly": True,
            "unverified": False,
        }

    @app.get("/api/v2/prompt-cards/{card_id}")
    async def v43_prompt_card_detail(card_id: str):
        try:
            card = prompt_cards.get_card(card_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "card": card, "readonly": True}

    @app.get("/api/v2/v43/presets")
    async def v43_presets_overview():
        data = v43_presets.overview()
        data["prompt_cards"] = prompt_cards.summary()
        return data

    # ---------------- 配音 / 配乐 ----------------
    @app.get("/api/v2/audio/backends")
    async def v2_audio_backends():
        tts = context.audio_registry.tts_status()
        music = context.audio_registry.music_status()
        return {
            "tts": tts,
            "music": music,
            "voices": {i["id"]: i.get("voices", []) for i in tts["items"]},
            "config": {
                "tts_backend": context.config.get("audio.tts_backend", "auto"),
                "voice": context.config.get("audio.voice", ""),
                "language": context.config.get("audio.language", "Chinese"),
                "bgm_volume": context.config.get("audio.bgm_volume", 0.25),
                "loudnorm": context.config.get("audio.loudnorm", True),
            },
            "note": "未安装后端时不会生成任何音频：只保留纯视频 / 本地 BGM / .srt 字幕（诚实降级）。",
            "unverified": True,
        }

    def _load_project_or_400(payload: dict) -> dict:
        pid = str(payload.get("project_id") or "")
        if not pid:
            raise HTTPException(400, "需要 project_id（先在「🎞️ 成片」保存一个工程）")
        proj = context.storyboards.load(pid)
        if not proj:
            raise HTTPException(404, "找不到这个成片工程")
        return proj

    @app.post("/api/v2/audio/voiceover")
    async def v2_audio_voiceover(payload: dict):
        proj = _load_project_or_400(payload)
        context.jobs.build_mutex()
        res = await context.audio.voiceover(
            proj,
            backend=str(payload.get("backend") or context.config.get("audio.tts_backend", "auto")),
            voice=str(payload.get("voice") or context.config.get("audio.voice", "") or ""),
            language=str(payload.get("language") or context.config.get("audio.language", "Chinese")),
            instruct=str(payload.get("instruct") or context.config.get("audio.instruct", "") or ""),
            ref_audio=str(payload.get("ref_audio") or ""),
            ref_text=str(payload.get("ref_text") or ""),
            speed=float(payload.get("speed") or 1.0),
            overflow=str(payload.get("overflow") or "pad"),
            keep_existing=bool(payload.get("keep_existing", True)),
        )
        if payload.get("save", True):
            proj["audio"] = res
            if res.get("voice_path"):
                proj.setdefault("output", {})["voice_path"] = res["voice_path"]
                proj["output"]["loudnorm"] = bool(payload.get("loudnorm", context.config.get("audio.loudnorm", True)))
            context.storyboards.save(proj)
        return res

    @app.post("/api/v2/audio/bgm")
    async def v2_audio_bgm(payload: dict):
        context.jobs.build_mutex()
        res = await context.audio.bgm(
            prompt=str(payload.get("prompt") or ""),
            duration_s=float(payload.get("duration_s") or 30.0),
            source=str(payload.get("source") or "auto"),
            lyrics=str(payload.get("lyrics") or ""),
            bpm=int(payload.get("bpm") or 0),
            seed=payload.get("seed"),
            keyword=str(payload.get("keyword") or ""),
            path=str(payload.get("path") or ""),
            key=str(payload.get("project_id") or "bgm"),
        )
        return res

    @app.post("/api/v2/audio/mix")
    async def v2_audio_mix(payload: dict):
        video = str(payload.get("video_path") or "").strip()
        if not video:
            raise HTTPException(400, "需要 video_path（要合成的视频）")
        video = str(_require_media_path(video, "video_path", must_exist=True))
        for key in ("voice_path", "bgm_path", "srt_path"):
            if payload.get(key):
                _require_media_path(str(payload[key]), key, must_exist=True)
        out = str(payload.get("output") or "")
        if not out:
            out = str(Path(context.config.output_dir) / time.strftime("%Y-%m-%d") / "audio" / f"有声_{time.strftime('%H%M%S')}.mp4")
        if not context.gallery.path_is_inside_output(out):
            raise HTTPException(403, "输出必须写在成品目录内")
        res = await asyncio.to_thread(
            context.audio.mix,
            video,
            out,
            voice_path=str(payload.get("voice_path") or ""),
            bgm_path=str(payload.get("bgm_path") or ""),
            bgm_volume=float(payload.get("bgm_volume") or 0.25),
            keep_original=bool(payload.get("keep_original", False)),
            loudnorm=bool(payload.get("loudnorm", True)),
            srt_path=str(payload.get("srt_path") or ""),
            burn_subtitles=bool(payload.get("burn_subtitles", False)),
            reencode_video=bool(payload.get("reencode_video", False)),
        )
        return res

    @app.post("/api/v2/audio/produce")
    async def v2_audio_produce(payload: dict):
        proj = _load_project_or_400(payload)
        video = str(payload.get("video_path") or (proj.get("assemble") or {}).get("output_path") or "").strip()
        if not video:
            raise HTTPException(400, "还没有成片视频：先点「合成成片」，或指定 video_path")
        video = str(_require_media_path(video, "video_path", must_exist=True))
        context.jobs.build_mutex()
        res = await context.audio.produce(
            proj,
            video,
            backend=str(payload.get("backend") or "auto"),
            voice=str(payload.get("voice") or ""),
            language=str(payload.get("language") or "Chinese"),
            instruct=str(payload.get("instruct") or ""),
            ref_audio=str(payload.get("ref_audio") or ""),
            ref_text=str(payload.get("ref_text") or ""),
            bgm_prompt=str(payload.get("bgm_prompt") or ""),
            bgm_source=str(payload.get("bgm_source") or "auto"),
            bgm_path=str(payload.get("bgm_path") or ""),
            bgm_volume=float(payload.get("bgm_volume") or 0.25),
            loudnorm=bool(payload.get("loudnorm", True)),
            keep_original=bool(payload.get("keep_original", False)),
        )
        proj["audio"] = res
        if (res.get("mix") or {}).get("ok"):
            proj.setdefault("assemble", {})["audio_output_path"] = res["mix"].get("output_path", "")
        context.storyboards.save(proj)
        return res

    @app.get("/api/v2/media/file")
    async def v2_media_file(path: str):
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise HTTPException(404, "文件不存在")
        if not _media_path_ok(p):
            raise HTTPException(403, "只能读取工作台自己的成品 / 数据 / 临时目录内的文件")
        return FileResponse(str(p))

    # ---------------- 参数矩阵 ----------------
    @app.post("/api/v2/grid/plan")
    async def v2_grid_plan(payload: dict):
        from .grid_matrix import build_matrix

        try:
            matrix = build_matrix(
                payload.get("axes") or {},
                max_cells=int(payload.get("max_cells") or context.config.get("grid.max_cells", 60)),
                allow_oversize=bool(payload.get("allow_oversize", False)),
            )
        except GridError as exc:
            raise HTTPException(400, str(exc))
        return matrix

    @app.post("/api/v2/grid/runs")
    async def v2_grid_create(payload: dict):
        try:
            run = context.grid_runner.create(
                payload.get("axes") or {},
                title=str(payload.get("title") or "参数矩阵对比"),
                prompt=str(payload.get("prompt") or ""),
                negative=str(payload.get("negative") or ""),
                template_id=str(payload.get("template_id") or ""),
                aspect=str(payload.get("aspect") or "1:1"),
                extra=payload.get("extra") if isinstance(payload.get("extra"), dict) else {},
                max_cells=int(payload.get("max_cells") or context.config.get("grid.max_cells", 60)),
                allow_oversize=bool(payload.get("allow_oversize", False)),
                wildcard=payload.get("wildcard") if isinstance(payload.get("wildcard"), dict) else None,
            )
        except GridError as exc:
            raise HTTPException(400, str(exc))
        return run

    @app.get("/api/v2/grid/runs")
    async def v2_grid_list():
        return {"items": context.grids.list(), "max_cells": int(context.config.get("grid.max_cells", 60))}

    @app.get("/api/v2/grid/runs/{rid}")
    async def v2_grid_get(rid: str):
        run = context.grids.load(rid)
        if not run:
            raise HTTPException(404, "找不到这个矩阵")
        return run

    @app.delete("/api/v2/grid/runs/{rid}")
    async def v2_grid_delete(rid: str):
        if not context.grids.delete(rid):
            raise HTTPException(404, "找不到这个矩阵")
        return {"ok": True}

    @app.post("/api/v2/grid/runs/{rid}/run")
    async def v2_grid_run(rid: str, payload: dict | None = None):
        payload = payload or {}
        if not context.grids.load(rid):
            raise HTTPException(404, "找不到这个矩阵")
        if rid in context.grid_runner.running:
            raise HTTPException(409, "这个矩阵正在运行")
        if payload.get("wait"):
            return await context.grid_runner.run(rid, skip_failed=bool(payload.get("skip_failed", True)))
        task = asyncio.create_task(context.grid_runner.run(rid, skip_failed=bool(payload.get("skip_failed", True))))
        context.grid_tasks[rid] = task
        return {"started": True, "run_id": rid, "note": "后台逐格出图中；轮询 GET /api/v2/grid/runs/{id} 看进度；完成后调 /html 生成对比页"}

    @app.post("/api/v2/grid/runs/{rid}/stop")
    async def v2_grid_stop(rid: str):
        if not context.grids.load(rid):
            raise HTTPException(404, "找不到这个矩阵")
        context.grid_runner.stop(rid)
        return {"ok": True, "note": "已请求停止：当前格跑完后停下，已完成的格保留（断点续跑）"}

    @app.post("/api/v2/grid/runs/{rid}/html")
    async def v2_grid_html(rid: str):
        if not context.grids.load(rid):
            raise HTTPException(404, "找不到这个矩阵")
        res = context.grid_runner.build_html(rid)
        if not res.get("ok"):
            raise HTTPException(400, res.get("error", "生成对比页失败"))
        return res

    @app.get("/api/v2/grid/runs/{rid}/html")
    async def v2_grid_html_get(rid: str):
        run = context.grids.load(rid)
        if not run or not run.get("html_path"):
            raise HTTPException(404, "还没生成对比页（先 POST 同一路径生成）")
        p = Path(run["html_path"])
        if not p.is_file():
            raise HTTPException(404, "对比页文件不见了")
        return FileResponse(str(p), media_type="text/html")

    # ---------------- 视频后处理 ----------------
    @app.get("/api/v2/post/catalog")
    async def v2_post_catalog():
        return context.post_processor.catalog()

    @app.get("/api/v2/post/queue")
    async def v2_post_queue():
        return context.post_queue.list()

    @app.post("/api/v2/post/queue")
    async def v2_post_add(payload: dict):
        if payload.get("source"):
            _require_media_path(str(payload["source"]), "source", must_exist=True)
        if payload.get("output"):
            out_s = str(payload["output"])
            if ".." in Path(out_s).parts or not context.gallery.path_is_inside_output(out_s):
                raise HTTPException(403, "输出必须写在成品目录内（禁止 .. 穿越）")
        for op in payload.get("ops") or []:
            if isinstance(op, dict) and op.get("image"):
                _require_media_path(str(op["image"]), "watermark_image 图片", must_exist=True)
        try:
            item = context.post_queue.add(payload)
        except PostError as exc:
            raise HTTPException(400, str(exc))
        return item

    @app.post("/api/v2/post/queue/start")
    async def v2_post_start(payload: dict | None = None):
        payload = payload or {}
        if context.post_queue.running:
            raise HTTPException(409, "队列正在运行")
        if payload.get("wait"):
            return await context.post_queue.process_all(skip_failed=bool(payload.get("skip_failed", True)))
        asyncio.create_task(context.post_queue.process_all(skip_failed=bool(payload.get("skip_failed", True))))
        return {"started": True, "note": "后台按顺序处理；失败的会跳过并保留原因，可续跑"}

    @app.post("/api/v2/post/queue/stop")
    async def v2_post_stop():
        context.post_queue.stop()
        return {"ok": True, "note": "已请求停止：当前项跑完后停下"}

    @app.post("/api/v2/post/queue/clear")
    async def v2_post_clear():
        return {"removed": context.post_queue.clear_finished()}

    @app.post("/api/v2/post/apply")
    async def v2_post_apply(payload: dict):
        src = str(payload.get("source") or "").strip()
        if not src:
            raise HTTPException(400, "需要 source（源视频路径）")
        src = str(_require_media_path(src, "source", must_exist=True))
        out = str(payload.get("output") or "").strip()
        if not out:
            out = str(Path(context.config.output_dir) / time.strftime("%Y-%m-%d") / "post" / (Path(src).stem + "_后处理.mp4"))
        elif ".." in Path(out).parts or not context.gallery.path_is_inside_output(out):
            raise HTTPException(403, "输出必须写在成品目录内（禁止 .. 穿越）")
        for op in payload.get("ops") or []:
            if isinstance(op, dict) and op.get("image"):
                _require_media_path(str(op["image"]), "watermark_image 图片", must_exist=True)
        res = await asyncio.to_thread(context.post_processor.apply, src, out, payload.get("ops") or [])
        return res

    # ---------------- 抠图 / 蒙版 ----------------
    @app.get("/api/v2/mask/backends")
    async def v2_mask_backends():
        await context.refresh_comfy_caps()
        return context.matting.status()

    @app.post("/api/v2/mask/apply")
    async def v2_mask_apply(payload: dict):
        b64 = payload.get("image_b64") or ""
        if not b64:
            raise HTTPException(400, "请上传图片（image_b64）")
        ops = payload.get("ops") or []
        for op in ops if isinstance(ops, list) else []:
            if isinstance(op, dict) and (op.get("with_image") or op.get("path")):
                other = str(op.get("with_image") or op.get("path"))
                if not _media_path_ok(other):
                    raise HTTPException(403, "合并蒙版的路径只能位于工作台的成品 / 数据 / 临时目录内")
        try:
            img = base64.b64decode(_strip_data_url(b64))
            mask = base64.b64decode(_strip_data_url(payload["mask_b64"])) if payload.get("mask_b64") else None
        except Exception:
            raise HTTPException(400, "image_b64 / mask_b64 不是合法 base64")
        try:
            out = await asyncio.to_thread(
                process_canvas,
                img,
                mask_bytes=mask,
                ops=ops,
                feather=float(payload.get("feather") or 0.0),
                invert=bool(payload.get("invert", False)),
                mode=str(payload.get("mode") or "cutout"),
            )
        except MaskError as exc:
            raise HTTPException(400, str(exc))
        out.pop("png_bytes", None)
        out["bytes"] = len(base64.b64decode(out.get("png_b64", "")))
        return out

    @app.post("/api/v2/mask/rembg")
    async def v2_mask_rembg(payload: dict):
        b64 = payload.get("image_b64") or ""
        if not b64:
            raise HTTPException(400, "请上传图片（image_b64）")
        try:
            img = base64.b64decode(_strip_data_url(b64))
        except Exception:
            raise HTTPException(400, "image_b64 不是合法 base64")
        res = await asyncio.to_thread(
            context.matting.remove_background,
            img,
            model=str(payload.get("model") or context.config.get("matting.rembg_model", "u2net")),
        )
        if res.get("png_bytes"):
            res["png_b64"] = base64.b64encode(res["png_bytes"]).decode("ascii")
            res.pop("png_bytes", None)
        if not res.get("ok"):
            raise HTTPException(409 if res.get("degraded") else 400, res.get("error", "抠图失败"))
        return res

    @app.get("/api/v2/mask/sam3")
    async def v2_mask_sam3():
        await context.refresh_comfy_caps()
        return context.matting.sam3_hint()

    # ---------------- 首次启动向导 / 界面模式 ----------------
    @app.get("/api/v2/setup/check")
    async def v2_setup_check():
        audio = context.audio_registry.tts_status()
        music = context.audio_registry.music_status()
        return await asyncio.to_thread(setup_wizard.check, context.config, audio_status=audio, music_status=music)

    @app.post("/api/v2/setup/apply")
    async def v2_setup_apply(payload: dict):
        res = await asyncio.to_thread(setup_wizard.apply, context.config, payload or {})
        context.comfy_client.base_url = str(context.config.get("comfyui.url", "http://127.0.0.1:8188")).rstrip("/")
        return res

    @app.get("/api/v2/ui/mode")
    async def v2_ui_mode():
        return {"mode": context.config.get("ui.mode", "novice"), "wizard_done": bool(context.config.get("ui.wizard_done", False))}

    @app.post("/api/v2/ui/mode")
    async def v2_ui_mode_set(payload: dict):
        mode = str(payload.get("mode") or "")
        if mode not in ("novice", "advanced"):
            raise HTTPException(400, "mode 只能是 novice 或 advanced")
        context.config.set("ui.mode", mode)
        context.config.save()
        return {"ok": True, "mode": mode}

    # ---------------- 本机性能历史 ----------------
    @app.get("/api/v2/stats/local")
    async def v2_stats_local():
        return context.prefs.stats_overview()

    # ================= v4.0.0：多项目工作区 / 通配符 / 备份恢复 =================
    # ---------------- 多项目工作区（纯元数据索引，不动成品文件） ----------------
    @app.get("/api/v2/projects")
    async def v4_projects_list(include_archived: bool = True):
        return {
            "items": context.projects.list(include_archived=include_archived),
            "active_id": context.projects.active_id(),
            "note": "项目只保存元数据索引（参考图路径 / 角色卡 / 提示词模板 / 通配符 / 成片工程 / 画廊标签备注），不移动也不删除你原有的成品文件。",
            "schema": context.projects.data.get("schema"),
        }

    @app.post("/api/v2/projects")
    async def v4_projects_create(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        rec = context.projects.create(name=str(payload.get("name") or ""), description=str(payload.get("description") or ""))
        return {"ok": True, "project": rec, "active_id": context.projects.active_id()}

    @app.get("/api/v2/projects/{pid}")
    async def v4_projects_get(pid: str):
        rec = context.projects.get(pid)
        if not rec:
            raise HTTPException(404, "找不到这个项目")
        return {**rec, "summary": context.projects.summary(rec), "active": pid == context.projects.active_id()}

    @app.put("/api/v2/projects/{pid}")
    async def v4_projects_update(pid: str, payload: dict):
        try:
            rec = context.projects.update(pid, payload or {})
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "project": rec, "summary": context.projects.summary(rec)}

    @app.post("/api/v2/projects/{pid}/activate")
    async def v4_projects_activate(pid: str):
        try:
            res = context.projects.activate(pid)
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, **res}

    @app.post("/api/v2/projects/{pid}/archive")
    async def v4_projects_archive(pid: str, payload: dict | None = None):
        archived = bool((payload or {}).get("archived", True))
        try:
            res = context.projects.set_archived(pid, archived)
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, **res}

    @app.delete("/api/v2/projects/{pid}")
    async def v4_projects_delete(pid: str):
        ok = context.projects.delete(pid)
        if not ok:
            raise HTTPException(404, "找不到这个项目")
        return {"ok": True, "note": "已删除项目元数据（成品/工程/角色卡文件不受影响）"}

    @app.post("/api/v2/projects/{pid}/refs")
    async def v4_projects_add_ref(pid: str, payload: dict):
        try:
            rec = context.projects.add_ref(pid, str((payload or {}).get("path") or ""), str((payload or {}).get("note") or ""))
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/refs/remove")
    async def v4_projects_remove_ref(pid: str, payload: dict):
        try:
            rec = context.projects.remove_ref(pid, str((payload or {}).get("path") or ""))
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/storyboards")
    async def v4_projects_bind_sb(pid: str, payload: dict):
        try:
            rec = context.projects.bind_storyboard(pid, str((payload or {}).get("storyboard_id") or ""))
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/storyboards/remove")
    async def v4_projects_unbind_sb(pid: str, payload: dict):
        try:
            rec = context.projects.unbind_storyboard(pid, str((payload or {}).get("storyboard_id") or ""))
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/characters")
    async def v4_projects_bind_char(pid: str, payload: dict):
        try:
            rec = context.projects.bind_character(pid, str((payload or {}).get("character_id") or ""))
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/characters/remove")
    async def v4_projects_unbind_char(pid: str, payload: dict):
        try:
            rec = context.projects.unbind_character(pid, str((payload or {}).get("character_id") or ""))
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/prompt-templates")
    async def v4_projects_add_tpl(pid: str, payload: dict):
        try:
            item = context.projects.add_prompt_template(pid, str((payload or {}).get("title") or ""), str((payload or {}).get("text") or ""))
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "item": item}

    @app.post("/api/v2/projects/{pid}/prompt-templates/remove")
    async def v4_projects_del_tpl(pid: str, payload: dict):
        try:
            rec = context.projects.remove_prompt_template(pid, str((payload or {}).get("template_id") or ""))
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        return {"ok": True, "project": rec}

    @app.post("/api/v2/projects/{pid}/gallery-meta")
    async def v4_projects_gallery_meta(pid: str, payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        item_id = str(payload.get("item_id") or "")
        if not item_id:
            raise HTTPException(400, "需要 item_id")
        present = {k: payload[k] for k in ("tags", "rating", "note") if k in payload}
        try:
            if payload.get("remove"):
                context.projects.remove_gallery_meta(pid, item_id)
                return {"ok": True, "removed": True}
            meta = context.projects.set_gallery_meta(pid, item_id, patch_present=present)
        except ProjectError as exc:
            raise HTTPException(404 if "找不到" in str(exc) else 400, str(exc))
        return {"ok": True, "item_id": item_id, "meta": meta}

    @app.get("/api/v2/projects/{pid}/export")
    async def v4_projects_export(pid: str):
        try:
            summary = context.projects.export_summary(pid, library=context.library, storyboards=context.storyboards, gallery=context.gallery)
        except ProjectError as exc:
            raise HTTPException(404, str(exc))
        resp = JSONResponse(summary)
        safe = "".join(ch for ch in pid if ch.isalnum() or ch in "_-") or "project"
        resp.headers["Content-Disposition"] = f'attachment; filename="project_{safe}.json"'
        return resp

    # ---------------- 提示词通配符 & 动态组合引擎 ----------------
    def _wildcard_cfg() -> dict:
        wc = context.config.get("wildcards", {}) or {}
        return wc if isinstance(wc, dict) else {}

    def _wildcard_libs(project: dict | None = None) -> dict[str, list[str]]:
        libs: dict[str, list[str]] = {}
        custom = str(_wildcard_cfg().get("dir") or "")
        if custom:
            libs.update(wildcards.load_libs_dir(custom))
        libs.update(context.wildcard_store.libs_dict())
        if isinstance(project, dict):
            for k, v in (project.get("wildcards") or {}).items():
                if isinstance(v, list) and v:
                    libs[str(k)] = [str(x) for x in v]
        return libs

    def _wildcard_vars(project: dict | None = None) -> dict:
        # 内置默认：{角色}/{风格}；有当前项目时用项目的角色名 / 风格覆盖
        v: dict = {"角色": "主角", "风格": "cinematic"}
        if isinstance(project, dict):
            ch = project.get("character") or {}
            v.update({"角色": ch.get("name") or "主角", "风格": project.get("style_id") or "cinematic"})
            for k, val in (project.get("wildcard_vars") or {}).items():
                if str(k).strip():
                    v[str(k)] = val
        return v

    @app.get("/api/v2/wildcards")
    async def v4_wildcards_list():
        cfg = _wildcard_cfg()
        return {
            "items": context.wildcard_store.list_libs(),
            "dir": str(context.wildcard_store.dir),
            "custom_dir": str(cfg.get("dir") or ""),
            "custom_libs": sorted(wildcards.load_libs_dir(cfg.get("dir") or "").keys()),
            "default_mode": str(cfg.get("default_mode") or "off"),
            "modes": [{"id": m, "label": wildcards.MODE_LABELS[m]} for m in wildcards.MODES],
            "note": "词库是数据目录/wildcards/<名字>.txt（每行一个候选，也可用设置里的 wildcards.dir 指向你自己的 .txt 目录）。提示词里写 {名字} 引用；{a|b|c} 直接选择；{角色}/{风格} 是项目内置变量。",
        }

    @app.post("/api/v2/wildcards")
    async def v4_wildcards_save(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        try:
            info = context.wildcard_store.save_lib(str(payload.get("name") or ""), payload.get("content") if payload.get("content") is not None else payload.get("lines") or "")
        except wildcards.WildcardError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True, "item": info}

    @app.get("/api/v2/wildcards/{name}")
    async def v4_wildcards_get(name: str):
        try:
            lines = context.wildcard_store.read_lib(name)
            safe = wildcards.safe_lib_name(name)
        except wildcards.WildcardError as exc:
            raise HTTPException(400, str(exc))
        if not lines:
            raise HTTPException(404, "找不到这个词库")
        return {"name": safe, "lines": lines, "count": len(lines)}

    @app.delete("/api/v2/wildcards/{name}")
    async def v4_wildcards_delete(name: str):
        try:
            ok = context.wildcard_store.delete_lib(name)
        except wildcards.WildcardError as exc:
            raise HTTPException(400, str(exc))
        if not ok:
            raise HTTPException(404, "找不到这个词库")
        return {"ok": True}

    @app.post("/api/v2/wildcards/preview")
    async def v4_wildcards_preview(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        text = str(payload.get("text") or "")
        if not text.strip():
            raise HTTPException(400, "请先写提示词")
        mode = str(payload.get("mode") or "random")
        proj = context.projects.get(str(payload.get("project_id") or context.projects.active_id() or "")) if (payload.get("project_id") or context.projects.active_id()) else None
        variables = _wildcard_vars(proj)
        if isinstance(payload.get("variables"), dict):
            variables.update(payload["variables"])
        try:
            res = wildcards.expand(
                text,
                mode=mode,
                seed=payload.get("seed"),
                index=int(payload.get("index") or 0),
                variables=variables,
                libs=_wildcard_libs(proj),
                max_results=int(payload.get("max_results") or _wildcard_cfg().get("max_results") or 128),
            )
        except (wildcards.WildcardError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        res["variables"] = sorted(variables.keys())
        res["note"] = res.get("note", "") + "；结果已同步到生图/视频/成片/矩阵的扩展字段"
        return res

    # ---------------- 备份 / 恢复中心 ----------------
    @app.get("/api/v2/backup/list")
    async def v4_backup_list():
        return {"items": context.backups.list_backups(), "backup_dir": str(context.backups.backup_dir), "note": "默认备份不含任何密钥；含密钥备份只在用户二次确认后才创建，醒目标注仅限本机保存。"}

    @app.post("/api/v2/backup/create")
    async def v4_backup_create(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        include_secrets = bool(payload.get("include_secrets", False))
        if include_secrets and not bool(payload.get("confirm_secrets", False)):
            raise HTTPException(400, "含密钥备份需要在请求里明确 confirm_secrets=true（明文密钥仅限本机保存，不推荐外发）")
        try:
            info = context.backups.create_backup(include_secrets=include_secrets, note=str(payload.get("note") or ""), kind="manual")
        except BackupError as exc:
            raise HTTPException(400, str(exc))
        return info

    @app.get("/api/v2/backup/verify")
    async def v4_backup_verify(name: str):
        try:
            return context.backups.verify_backup(name)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        except BackupError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/v2/backup/restore")
    async def v4_backup_restore(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        if not payload.get("confirm"):
            raise HTTPException(400, "恢复会覆盖当前配置与数据：请先点「校验」确认完整，再在请求里带 confirm=true（恢复前会自动创建回滚点）")
        try:
            return context.backups.restore_backup(str(payload.get("name") or ""))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        except BackupError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/v2/backup/download/{name}")
    async def v4_backup_download(name: str):
        try:
            p = context.backups._resolve_name(name)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        except BackupError as exc:
            raise HTTPException(400, str(exc))
        return FileResponse(str(p), filename=p.name, media_type="application/zip")

    # ---------------- v4.2.0：一键模板（首帧抄运镜 / 漫剧分镜） ----------------
    def _oneclick_public_payload(built: dict) -> dict:
        """接口回显用：去掉超大的 image_b64，只留长度。"""
        out = dict(built)
        b64 = out.pop("image_b64", "") or ""
        out["image_b64_bytes"] = len(b64)
        return out

    def _oneclick_build_camera(payload: dict) -> dict:
        payload = payload if isinstance(payload, dict) else {}
        try:
            return oneclick_templates.build_camera_move_payload(
                str(payload.get("preset_id") or ""),
                image_path=payload.get("image_path") or None,
                image_b64=payload.get("image_b64") or None,
                allowed_roots=_media_roots(),
                resolution=payload.get("resolution") or None,
                duration_s=payload.get("duration_s"),
                steps=payload.get("steps"),
                intensity=payload.get("intensity"),
                subject=str(payload.get("subject") or ""),
                scene=str(payload.get("scene") or ""),
                extra=str(payload.get("extra") or payload.get("user_prompt") or ""),
                seed=payload.get("seed"),
                profile=payload.get("profile") or oneclick_templates.DEFAULT_PROFILE,
                fps=payload.get("fps") or oneclick_templates.DEFAULT_FPS,
            )
        except oneclick_templates.PathBlockedError as exc:
            raise HTTPException(403, str(exc))
        except oneclick_templates.OneClickError as exc:
            raise HTTPException(400, str(exc))

    def _oneclick_build_comic(payload: dict) -> dict:
        payload = payload if isinstance(payload, dict) else {}
        try:
            base_seed = int(payload.get("base_seed") or 100001)
        except Exception:
            raise HTTPException(400, "base_seed 必须是整数")
        try:
            proj = oneclick_templates.expand_comic_preset(
                str(payload.get("preset_id") or ""),
                premise=str(payload.get("premise") or payload.get("storyline") or ""),
                character=str(payload.get("character") or ""),
                shot_count=payload.get("shot_count"),
                title=str(payload.get("title") or ""),
                base_seed=base_seed,
                intensity=payload.get("intensity"),
            )
        except oneclick_templates.OneClickError as exc:
            raise HTTPException(400, str(exc))
        context.storyboards.save(proj)
        try:
            active = context.projects.active_id()
            if active:
                context.projects.bind_storyboard(active, proj["id"])
        except Exception:
            pass
        return proj

    @app.get("/api/v2/oneclick/camera-presets")
    async def v42_oneclick_camera_presets():
        return {
            "items": oneclick_templates.list_camera_presets(),
            "intensities": [
                {"id": k, "name": oneclick_templates.INTENSITY_LABELS[k]["zh"]} for k in oneclick_templates.INTENSITY_CHOICES
            ],
            "defaults": {
                "model_type": oneclick_templates.FASTH3_OMNI_MODEL,
                "profile": oneclick_templates.DEFAULT_PROFILE,
                "steps": oneclick_templates.DEFAULT_STEPS,
                "steps_locked": True,
                "steps_note": oneclick_templates.STEPS_NOTE,
                "resolution": oneclick_templates.DEFAULT_RESOLUTION,
                "fps": oneclick_templates.DEFAULT_FPS,
                "lora_folder": oneclick_templates.LORA_FOLDER,
                "lora_settings_field": oneclick_templates.LORA_SETTINGS_FIELD,
            },
            "honest_note": oneclick_templates.HONEST_NOTE,
            "unverified": True,
        }

    @app.get("/api/v2/oneclick/comic-presets")
    async def v42_oneclick_comic_presets():
        return {
            "items": oneclick_templates.list_comic_presets(),
            "aspect": "9:16",
            "honest_note": oneclick_templates.COMIC_HONEST_NOTE,
            "unverified": True,
        }

    @app.post("/api/v2/oneclick/camera-move/build")
    async def v42_oneclick_camera_build(payload: dict):
        built = _oneclick_build_camera(payload)
        oc = built.get("oneclick") or {}
        return {
            "ok": True,
            "preset": oneclick_templates.get_camera_preset(oc.get("preset_id", "")),
            "payload": _oneclick_public_payload(built),
            "honest_note": oneclick_templates.HONEST_NOTE,
            "unverified": True,
        }

    @app.post("/api/v2/oneclick/camera-move/launch")
    async def v42_oneclick_camera_launch(payload: dict):
        built = _oneclick_build_camera(payload)
        # 走现有生视频任务路径：GpuMutex 显存互斥 / is_ref2va 判定 / OOM 重试全部保留
        job = context.jobs.submit_video(built)
        oc = built.get("oneclick") or {}
        return {
            "ok": True,
            "job": job.to_dict(full=False),
            "preset": oneclick_templates.get_camera_preset(oc.get("preset_id", "")),
            "payload": _oneclick_public_payload(built),
            "honest_note": oneclick_templates.HONEST_NOTE,
            "unverified": True,
        }

    @app.post("/api/v2/oneclick/comic-storyboard/build")
    async def v42_oneclick_comic_build(payload: dict):
        proj = _oneclick_build_comic(payload)
        return {
            "ok": True,
            "project": proj,
            "started": False,
            "honest_note": oneclick_templates.COMIC_HONEST_NOTE,
            "unverified": True,
        }

    @app.post("/api/v2/oneclick/comic-storyboard/launch")
    async def v42_oneclick_comic_launch(payload: dict):
        payload = payload if isinstance(payload, dict) else {}
        proj = _oneclick_build_comic(payload)
        pid = proj["id"]
        started = False
        # 只有明确传 start=true 才启动现有成片 pipeline（避免误触发起长任务）
        if payload.get("start") is True:
            if pid in context.storyboard_runner.running:
                raise HTTPException(409, "该工程正在运行")
            task = asyncio.create_task(context.storyboard_runner.run(pid))
            context.storyboard_tasks[pid] = task
            started = True
        return {
            "ok": True,
            "project": proj,
            "started": started,
            "note": "后台逐镜运行中：ComfyUI 出首帧 → WanGP 图生视频；轮询 GET /api/v2/storyboard/projects/{id} 看进度" if started else "已保存为成片工程，尚未开始逐镜生成",
            "honest_note": oneclick_templates.COMIC_HONEST_NOTE,
            "unverified": True,
        }

    # ---------------- 前端静态 ----------------
    app.include_router(build_bridge_router(context))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        f = STATIC_DIR / "index.html"
        if not f.exists():
            return HTMLResponse("<h1>低显存 AI 工作台</h1><p>前端文件缺失</p>")
        return HTMLResponse(f.read_text(encoding="utf-8"))

    @app.on_event("shutdown")
    async def _shutdown():
        await context.shutdown()

    return app


def _strip_data_url(b64: str) -> str:
    if "," in b64 and b64.strip().startswith("data:"):
        return b64.split(",", 1)[1]
    return b64


def main():  # pragma: no cover
    import uvicorn

    cfg = Config()
    app = create_app(cfg)
    port = int(cfg.get("lan.port", 8765))
    # 默认只监听本机；开启手机遥控时才监听 0.0.0.0（仅局域网）
    host = "0.0.0.0" if cfg.get("lan.enabled", False) else "127.0.0.1"
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
