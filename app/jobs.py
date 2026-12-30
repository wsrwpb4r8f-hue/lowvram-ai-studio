"""生成任务调度：显存互斥 → 启动/连接 ComfyUI → 组装工作流 → OOM 自动重试 → 归档成品。

生视频走 WanGP CLI 独立子进程（不嵌入网页）。所有真实 GPU 路径未在本沙盒实测。
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import error_translator, wildcards
from .comfy_client import ComfyClient, ComfyError, ComfyOOMError, extract_outputs
from .gallery import GalleryStore
from .gpu_mutex import GpuBusyError, GpuMutex
from .oom_retry import run_with_oom_retry_async
from .preferences import PreferenceStore
from .prompt_tools import apply_prompt_pipeline
from .processes import resolve_service_python
from .templates import auto_tune_for_checkpoint, effective_params, get_aspect, get_template, required_model_files, template_model_family
from .vram import GpuMonitor
from .wangp_client import (
    FASTH3_OMNI_FIXED_STEPS,
    WangPClient,
    WanGPResult,
    build_settings,
    error_tail,
    format_failure_detail,
    is_fasth3_omni_model,
    is_ref2va_model,
    normalize_wangp_loras,
    resolve_wangp_lora_dir,
)
from .wangp_features import detect_wangp_version, draft_params, normalize_profile, refine_params, resolve_video_feature_plan
from .workflows import (
    detect_flux_clip_type,
    build_flux2_gguf_txt2img,
    build_flux2_img2img,
    build_flux2_txt2img,
    build_sdxl_img2img,
    build_sdxl_inpaint,
    build_sdxl_txt2img,
    build_upscale,
    build_zimage_turbo_txt2img,
)


class JobError(Exception):
    pass


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued/running/retrying/done/failed/cancelled
    progress: float = 0.0
    stage: str = "排队中"
    message: str = ""
    changes: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    result: dict | None = None
    error: str = ""
    error_zh: dict | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    events: deque = field(default_factory=lambda: deque(maxlen=60))
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)

    def add_event(self, kind: str, **data) -> None:
        self.events.append({"ts": time.time(), "type": kind, **data})

    def to_dict(self, full: bool = True) -> dict:
        d = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(self.progress, 1),
            "stage": self.stage,
            "message": self.message,
            "changes": list(self.changes),
            "attempts": self.attempts,
            "params": self.params,
            "error": self.error,
            "error_zh": self.error_zh,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "unverified": True,
        }
        if full:
            d["result"] = self.result
            d["events"] = list(self.events)[-30:]
        return d


# ---------------- ComfyUI 门面 ----------------
class ComfyFacade:
    """封装 ProcessManager + ComfyClient，供 JobManager 和 API 使用。"""

    def __init__(self, config, processes, client: ComfyClient, gpu_monitor: GpuMonitor | None = None):
        self.config = config
        self.processes = processes
        self.client = client
        self.gpu_monitor = gpu_monitor

    async def is_alive(self) -> bool:
        return await self.client.is_alive()

    async def ensure_ready(self) -> None:
        if await self.is_alive():
            return
        if not self.config.get("comfyui.auto_start", True):
            raise JobError("ComfyUI 没在运行，且设置里关闭了「自动启动」")
        self.processes.start("comfyui")
        ok = await asyncio.to_thread(self.processes.wait_ready, "comfyui", 180.0)
        if not ok or not await self.is_alive():
            st = self.processes.status("comfyui")
            raise JobError(f"ComfyUI 启动失败：{st.get('last_error') or '等待就绪超时'}")

    async def free(self) -> None:
        await self.client.free(True, True)

    async def stop_if_owned(self) -> bool:
        st = self.processes.status("comfyui")
        if st.get("owned"):
            self.processes.stop("comfyui")
            return True
        return False

    async def restart_with_reserve(self, reserve_gb: float) -> bool:
        """新版 ComfyUI 动态显存：用 --reserve-vram 预留显存（仅在进程是工作台拉起时才重启）。"""
        st = self.processes.status("comfyui")
        if not st.get("owned"):
            return False
        args = list(self.config.get("comfyui.extra_args", []) or [])
        new_args = [a for a in args if a != "--reserve-vram" and not str(a).replace(".", "").isdigit()]
        new_args += ["--reserve-vram", str(reserve_gb)]
        self.processes.stop("comfyui")
        old = self.config.get("comfyui.extra_args", [])
        self.config.set("comfyui.extra_args", new_args)
        try:
            self.processes.start("comfyui")
            ok = await asyncio.to_thread(self.processes.wait_ready, "comfyui", 180.0)
            return ok
        finally:
            self.config.set("comfyui.extra_args", old)

    async def has_node(self, node_cls: str) -> bool:
        """向 ComfyUI 的 /object_info 预检一个节点是否存在（不认识返回 False）。"""
        try:
            fn = getattr(self.client, "object_info", None)
            if fn is not None:
                info = await fn(node_cls)
            else:  # 测试替身 / 旧门面只有原始 client
                r = await self.client.client.get(self.client._url(f"/object_info/{node_cls}"))
                if r.status_code != 200:
                    return False
                info = r.json()
            return isinstance(info, dict) and node_cls in info
        except Exception:
            return False

    async def capabilities(self) -> dict:
        """探测本机 ComfyUI 支持哪些 v3 工作流需要的节点/能力（不下载任何东西）。"""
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
            alive = await self.is_alive()
        except Exception:
            alive = False
        caps["online"] = bool(alive)
        if not alive:
            caps["note"] = "ComfyUI 未运行：无法预检节点，以下能力一律按「不可用」处理（不会盲提交）"
            return caps
        checks = {
            "gguf": "UnetLoaderGGUF",
            "sam3": "SAM3_Detect",
            "frame_interpolation": "FrameInterpolate",
            "seedvr2": "SeedVR2Preprocess",  # 显示名 Pre-Process SeedVR2 Input（ComfyUI v0.28+ 原生节点）
            "zimage": "ModelSamplingAuraFlow",
        }
        for key, node in checks.items():
            caps[key] = await self.has_node(node)
        caps["note"] = "由 /object_info 逐项探测；未命中说明该节点不存在或 ComfyUI 版本过旧"
        return caps

    async def choices(self, node_cls: str, field_name: str) -> list[str]:
        try:
            fn = getattr(self.client, "object_info", None)
            if fn is not None:
                info = await fn(node_cls)
            else:
                r = await self.client.client.get(self.client._url(f"/object_info/{node_cls}"))
                r.raise_for_status()
                info = r.json()
            node = (info or {}).get(node_cls, {})
            req = (node.get("input") or {}).get("required") or {}
            spec = req.get(field_name)
            if isinstance(spec, list) and spec and isinstance(spec[0], list):
                return [str(x) for x in spec[0]]
        except Exception:
            return []
        return []


# ---------------- WanGP 门面 ----------------
class WangPFacade:
    def __init__(self, config, log_cb=None):
        self.config = config
        self.log_cb = log_cb

    def client(self) -> WangPClient:
        return WangPClient(
            wangp_path=self.config.get("wangp.path", ""),
            python_exe=self._python(),
            script=self.config.get("wangp.script", "wgp.py"),
            extra_args=self.config.get("wangp.extra_args", []) or [],
            env=self.config.subprocess_env(),
            log_cb=self.log_cb,
        )

    def _python(self) -> str:
        """v4.1.0：使用与 ProcessManager 同一套严格校验（缺 torch / 路径不存在直接报错，不回退工作台 venv）。"""
        return resolve_service_python(self.config, "wangp")

    def available(self) -> bool:
        return self.client().available()


# ---------------- JobManager ----------------
class JobManager:
    def __init__(
        self,
        config,
        comfy: ComfyFacade,
        wangp: WangPFacade,
        gpu_mutex: GpuMutex,
        prefs: PreferenceStore,
        gallery: GalleryStore,
        gpu_monitor: GpuMonitor | None = None,
    ):
        self.config = config
        self.comfy = comfy
        self.wangp = wangp
        self.gpu_mutex = gpu_mutex
        self.prefs = prefs
        self.gallery = gallery
        self.gpu_monitor = gpu_monitor or GpuMonitor()
        self.jobs: dict[str, Job] = {}
        self.tasks: dict[str, asyncio.Task] = {}

    # ---------- 公共 ----------
    def get_job(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict]:
        return [j.to_dict(full=False) for j in sorted(self.jobs.values(), key=lambda x: x.created_at, reverse=True)[:50]]

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.status in ("done", "failed", "cancelled"):
            return False
        job.cancel_event.set()
        job.message = "正在取消…"
        return True

    def cancel_video_jobs(self) -> None:
        for j in self.jobs.values():
            if j.kind == "video" and j.status in ("queued", "running", "retrying"):
                j.cancel_event.set()

    def active_video_running(self) -> bool:
        return any(j.kind == "video" and j.status in ("queued", "running", "retrying") for j in self.jobs.values())

    async def _stop_video_jobs(self) -> None:
        """切换生图前：取消并把正在跑的 WanGP 生视频子进程停掉（只动工作台自己拉起的任务）。"""
        self.cancel_video_jobs()
        for j in self.jobs.values():
            if j.kind == "video" and j.status in ("queued", "running", "retrying"):
                t = self.tasks.get(j.id)
                if t is not None:
                    try:
                        await asyncio.wait_for(asyncio.shield(t), timeout=10.0)
                    except Exception:
                        pass

    async def shutdown(self) -> None:
        for j in self.jobs.values():
            if j.status in ("queued", "running", "retrying"):
                j.cancel_event.set()
        for t in self.tasks.values():
            t.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    # ---------- 显存互斥 ----------
    def _wildcard_libs(self) -> dict:
        libs: dict = {}
        try:
            libs.update(wildcards.load_libs_dir(self.config.get("wildcards.dir", "") or ""))
            libs.update(wildcards.load_libs_dir(Path(self.config.data_dir) / "wildcards"))
        except Exception:
            pass
        return libs

    def build_mutex(self) -> GpuMutex:
        """用当前门面刷新互斥回调（真实运行时用）。"""
        gm = self.gpu_mutex
        gm.free_comfy = self.comfy.free
        gm.stop_comfy = self.comfy.stop_if_owned
        gm.stop_wangp = self._stop_video_jobs
        gm.free_mb = lambda: self.gpu_monitor.free_mb()
        req = float(self.config.get("gpu.required_free_mb", 6500))
        gm.required_free_mb = req
        gm.timeout_s = float(self.config.get("gpu.release_timeout_s", 25))
        return gm

    # ---------- 生图 ----------
    def submit_image(self, req: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind="image", stage="排队中")
        self.jobs[job.id] = job
        self.tasks[job.id] = asyncio.create_task(self._run_image(job, req))
        return job

    async def _run_image(self, job: Job, req: dict) -> None:
        t0 = time.time()
        job.started_at = t0
        acquired = False
        try:
            job.status = "running"
            job.stage = "准备参数"
            template = get_template(req.get("template_id") or "realistic")
            style_id = template["id"]
            mode = req.get("mode") or "txt2img"
            overrides = {k: req.get(k) for k in ("aspect", "width", "height", "steps", "cfg", "sampler", "scheduler", "negative", "denoise", "lora", "lora_strength", "quality_tags")}
            overrides = {k: v for k, v in overrides.items() if v not in (None, "")}
            pref = self.prefs.get_preferred(style_id)
            explicit_steps = ("steps" in overrides) or bool(isinstance(pref, dict) and pref.get("steps") not in (None, ""))
            model_family = template_model_family(template, self.config)
            params = effective_params(template, pref, overrides, family=model_family)
            seed = req.get("seed")
            if seed is None or seed == "":
                import random

                seed = random.randint(1, 2**31 - 1)
            seed = int(seed)
            # 提示词通配符展开（v4.0.0）：可选；失败直接报中文原因，不静默忽略
            prompt_source = req.get("prompt", "")
            wc = req.get("wildcards") if isinstance(req.get("wildcards"), dict) else None
            wc_exp = None
            if wc:
                try:
                    wc_exp = wildcards.expand_for_prompt(prompt_source, wc, libs=self._wildcard_libs(), default_seed=seed)
                except wildcards.WildcardError as exc:
                    raise JobError(f"通配符展开失败：{exc}")
                if wc_exp and wc_exp.get("results"):
                    prompt_source = wc_exp["results"][0]
            # 提示词管线
            gen_cfg = self.config.get("generation", {})
            pipeline = apply_prompt_pipeline(
                prompt_source,
                template,
                auto_translate=bool(gen_cfg.get("auto_translate_zh", True)) and req.get("translate", True) is not False,
                quality_tags=bool(gen_cfg.get("quality_tags", True)),
                online_translate=bool(gen_cfg.get("online_translate", False)),
            )
            prompt_en = pipeline["prompt"]
            negative = params.get("negative") or template.get("negative", "")
            if pipeline["translation"].get("method") == "local" and pipeline["translation"].get("unresolved"):
                job.changes.append("提示词含本地词典没翻出的中文：" + "、".join(pipeline["translation"]["unresolved"][:6]))
            job.params = {"template": style_id, "mode": mode, "seed": seed, "prompt": prompt_en, "original_prompt": req.get("prompt", ""), "params": params, "translation": pipeline["translation"]}
            if wc_exp:
                job.params["wildcard"] = {k: wc_exp.get(k) for k in ("mode", "seed", "index", "source", "results", "unresolved")}
                job.changes.append(f"通配符已展开（{wc_exp['mode']}，seed {wc_exp['seed']}）：{wc_exp['results'][0][:100]}")
            # v2.0：Multi-LoRA 叠加（兼容 v0.1 的单 lora 字段）
            from .lora_library import validate_stack_for_engine
            from .workflows import normalize_loras

            loras = normalize_loras(req.get("loras") or [], req.get("lora"), float(req.get("lora_strength") or params.get("lora_strength") or 0.7))
            stack_check = validate_stack_for_engine(self.config, loras, template["engine"])
            if loras and not stack_check["ok"]:
                raise JobError("LoRA 与底模架构不匹配，已拦住：" + "；".join(stack_check["errors"]))
            for w in stack_check.get("warnings") or []:
                job.changes.append(w)
            job.params["loras"] = loras

            # 显存互斥
            job.stage = "显存互斥检查"
            try:
                mutex_notes = await self.build_mutex().acquire("image", count=True)
                acquired = True
                for n in mutex_notes:
                    if n:
                        job.changes.append(n)
            except GpuBusyError as exc:
                raise JobError(str(exc))

            job.stage = "检查 ComfyUI"
            await self.comfy.ensure_ready()
            job.add_event("stage", stage="ComfyUI 就绪")

            # v3.0：进阶引擎（FLUX.2 klein GGUF / Z-Image Turbo NVFP4）
            engine_override = str(req.get("engine_override") or "").strip()
            engine = engine_override or template["engine"]
            if engine_override:
                job.changes.append(f"使用进阶引擎：{engine_override}")
            if engine not in ("sdxl", "flux2_klein", "flux2_gguf", "zimage_turbo"):
                raise JobError(f"未知的引擎：{engine}")
            if engine in ("flux2_gguf", "zimage_turbo"):
                missing = await self._missing_nodes(engine)
                if missing:
                    raise JobError(self._node_install_hint(engine, missing))

            # 解析模型文件名
            model_info = await self._resolve_image_models(template, mode, engine)
            if mode in ("inpaint",) and engine != "sdxl":
                job.changes.append("局部重绘使用 SDXL 底模（FLUX.2 klein 局部重绘工作流未验证，暂不启用）")
                engine = "sdxl"
                model_info = await self._resolve_image_models(template, "sdxl_forced")
            # v4.1.0：按实际解析到的模型/文本编码器文件名判定 Flux 家族；flux3 Klein 默认 16 步
            if engine == "flux2_klein" and model_info.get("unet") and model_info.get("clip"):
                actual_family = detect_flux_clip_type(str(model_info.get("unet", "")), str(model_info.get("clip", "")))
                model_info["clip_type"] = actual_family
                if actual_family == "flux3":
                    model_info["label"] = "FLUX.3 Image Klein（flux3）"
                if not explicit_steps:
                    target_steps = int(template.get("flux3_default_steps", 16)) if actual_family == "flux3" else int(template.get("steps", 4))
                    if int(params.get("steps", 0)) != target_steps:
                        params["steps"] = target_steps
                        job.changes.append(
                            f"检测到 FLUX.3 Klein（flux3）模型：默认步数设为 {target_steps}（可在参数里手动改）"
                            if actual_family == "flux3"
                            else f"检测到 FLUX.2 Klein（flux2）模型：默认步数设为 {target_steps}"
                        )
                # 若用户显式给了步数（本次参数或偏好），则保留用户值（保持可配置）
                if explicit_steps and "steps" in overrides:
                    params["steps"] = int(overrides["steps"])

            # 上传输入图
            image_name = ""
            mask_name = ""
            if mode in ("img2img", "inpaint"):
                if not req.get("image_b64"):
                    raise JobError("图生图/局部重绘需要上传一张图片")
                img_bytes = base64.b64decode(_strip_data_url(req["image_b64"]))
                image_name = await self.comfy.client.upload_image(f"lvstudio_in_{uuid.uuid4().hex[:6]}.png", img_bytes, subfolder="lvstudio")
            if mode == "inpaint":
                if not req.get("mask_b64"):
                    raise JobError("局部重绘需要上传/涂抹遮罩（白色为重绘区域）")
                mask_bytes = base64.b64decode(_strip_data_url(req["mask_b64"]))
                mask_name = await self.comfy.client.upload_image(f"lvstudio_mask_{uuid.uuid4().hex[:6]}.png", mask_bytes, subfolder="lvstudio")

            # 放大模型
            upscale_model = ""
            if req.get("auto_upscale") or (template.get("recommend_upscale") and bool(gen_cfg.get("auto_upscale", False))):
                upscale_model = await self._resolve_upscale_model()

            async def attempt_fn(cur: dict) -> dict:
                job.stage = "生成中"
                if cur.get("low_vram") and engine == "sdxl":
                    if cur.get("reserve_vram_gb"):
                        try:
                            restarted = await self.comfy.restart_with_reserve(float(cur["reserve_vram_gb"]))
                            if restarted:
                                job.add_event("info", message=f"已用 --reserve-vram {cur['reserve_vram_gb']} 重启 ComfyUI（动态显存预留）")
                        except Exception:
                            pass
                wf = await self._build_image_workflow(
                    engine=engine, mode=mode, template=template, model_info=model_info, cur=cur,
                    prompt=prompt_en, negative=negative, seed=seed, image_name=image_name, mask_name=mask_name,
                    loras=loras,
                )
                job.params["workflow"] = wf
                job.params["params"] = cur
                return await self._run_comfy_workflow(job, wf, timeout=900.0)

            async def on_change(attempt_no: int, changes: list[str], new_params: dict) -> None:
                job.status = "retrying"
                job.stage = f"爆显存 → 第 {attempt_no} 次自动降参重试"
                text = f"第 {attempt_no} 次重试：" + "；".join(changes)
                job.changes.append(text)
                job.add_event("retry", attempt=attempt_no, changes=changes)
                job.message = text
                try:
                    await self.comfy.free()
                except Exception:
                    pass

            async def before_retry(new_params: dict) -> None:
                try:
                    await self.comfy.free()
                except Exception:
                    pass

            outcome = await run_with_oom_retry_async(attempt_fn, params, "image", max_retries=3, on_change=on_change, before_retry=before_retry)
            job.attempts = [a.to_dict() for a in outcome.attempts]
            for c in outcome.changes_log:
                if c not in job.changes:
                    job.changes.append(c)
            if not outcome.success:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                raise JobError(outcome.error or "生成失败")
            final_params = outcome.final_params
            job.status = "running"
            history = outcome.result
            outputs = extract_outputs(history)
            if not outputs:
                raise JobError("ComfyUI 完成了但没有返回图片（检查模板/工作流是否包含 SaveImage）")
            files: list[dict] = []
            for o in outputs:
                data = await self.comfy.client.view_bytes(o["filename"], o.get("subfolder", ""), o.get("type", "output"))
                files.append({"filename": o["filename"], "data": data})
            duration = time.time() - t0
            record = {
                "prompt": prompt_en,
                "original_prompt": req.get("prompt", ""),
                "negative": negative,
                "style_id": style_id,
                "template_name": template["name"],
                "mode": mode if engine == "sdxl" or mode == "txt2img" else mode,
                "engine": engine,
                "model": model_info.get("label", ""),
                "model_files": {k: v for k, v in model_info.items() if k != "label"},
                "seed": seed,
                "loras": loras,
                "params": final_params,
                "initial_params": params,
                "changes": list(job.changes),
                "attempts": job.attempts,
                "duration_s": round(duration, 2),
                "wildcard": (job.params or {}).get("wildcard"),
                "unverified": True,
                "note": "未验证，等本机实测：请在第一次本机运行时核对出图结果",
            }
            saved = self.gallery.save_outputs("image", files, record)
            items = saved["items"]

            # 自动放大修复
            if upscale_model:
                try:
                    job.stage = "放大修复"
                    up_bytes = files[0]["data"]
                    up_name = await self.comfy.client.upload_image(f"lvstudio_up_{uuid.uuid4().hex[:6]}.png", up_bytes, subfolder="lvstudio")
                    wf_up = build_upscale(image_name=up_name, upscale_model=upscale_model)
                    hist_up = await self._run_comfy_workflow(job, wf_up, timeout=600.0)
                    outs_up = extract_outputs(hist_up)
                    if outs_up:
                        data_up = await self.comfy.client.view_bytes(outs_up[0]["filename"], outs_up[0].get("subfolder", ""), outs_up[0].get("type", "output"))
                        rec_up = dict(record)
                        rec_up.update({"mode": "upscale", "upscale_model": upscale_model, "source_file": items[0]["path"], "duration_s": round(time.time() - t0, 2)})
                        saved_up = self.gallery.save_outputs("image", [{"filename": outs_up[0]["filename"], "data": data_up}], rec_up)
                        items += saved_up["items"]
                        job.changes.append(f"已自动放大修复（{upscale_model}）")
                except Exception as exc:
                    job.changes.append(f"自动放大失败（不阻止出图）：{exc}")

            # A/B 参数对比
            candidates = [{"label": "A", "params": final_params, "items": items}]
            if req.get("ab_test"):
                job.stage = "参数对比 B 组生成中"
                variant = _variant_params(final_params, engine)
                try:
                    wf_b = await self._build_image_workflow(
                        engine=engine, mode=mode, template=template, model_info=model_info, cur=variant,
                        prompt=prompt_en, negative=negative, seed=seed, image_name=image_name, mask_name=mask_name,
                        filename_prefix="LVStudio_B", loras=loras,
                    )
                    hist_b = await self._run_comfy_workflow(job, wf_b, timeout=900.0)
                    outs_b = extract_outputs(hist_b)
                    if outs_b:
                        data_b = await self.comfy.client.view_bytes(outs_b[0]["filename"], outs_b[0].get("subfolder", ""), outs_b[0].get("type", "output"))
                        rec_b = dict(record)
                        rec_b.update({"params": variant, "changes": list(job.changes) + ["A/B 对比 B 组参数：" + ", ".join(f"{k}={v}" for k, v in variant.items() if final_params.get(k) != v)]})
                        saved_b = self.gallery.save_outputs("image", [{"filename": outs_b[0]["filename"], "data": data_b}], rec_b)
                        candidates.append({"label": "B", "params": variant, "items": saved_b["items"]})
                except Exception as exc:
                    job.changes.append(f"A/B 对比的 B 组失败（不影响 A 组）：{exc}")

            # 历史统计
            vram = self.gpu_monitor.query()
            self.prefs.record_run(
                "image",
                style_id,
                duration,
                vram_free_mb=vram.get("free_mb") if vram.get("available") else None,
                vram_used_mb=vram.get("used_mb") if vram.get("available") else None,
                size=f"{final_params.get('width')}x{final_params.get('height')}",
                retries=max(0, len(outcome.attempts) - 1),
                success=True,
                oom=False,
            )
            job.result = {"items": items, "candidates": candidates, "record": record, "stats": self.prefs.run_stats_summary("image", style_id)}
            job.progress = 100.0
            job.status = "done"
            job.stage = "完成"
            job.message = "出图完成" + ("（含 A/B 两组，点选更喜欢的一组可记住参数）" if len(candidates) > 1 else "")
            job.finished_at = time.time()
        except (JobCancelled, asyncio.CancelledError):
            job.status = "cancelled"
            job.stage = "已取消"
            job.message = "任务已取消"
            job.finished_at = time.time()
        except Exception as exc:
            job.status = "failed"
            job.stage = "出错"
            job.error = str(exc)
            tr = error_translator.summarize(str(exc))
            job.error_zh = tr
            job.message = (tr["title"] + "：" + tr["reason"]) if tr else f"生成失败：{exc}"
            job.finished_at = time.time()
            try:
                vram_f = self.gpu_monitor.query()
                self.prefs.record_run(
                    "image",
                    str((job.params or {}).get("template") or "unknown"),
                    time.time() - t0,
                    vram_free_mb=vram_f.get("free_mb") if vram_f.get("available") else None,
                    vram_used_mb=vram_f.get("used_mb") if vram_f.get("available") else None,
                    success=False,
                    oom=bool(error_translator.is_oom_text(str(exc))),
                )
            except Exception:
                pass
        finally:
            try:
                if acquired:
                    await self.build_mutex().release("image", count=True)
            except Exception:
                pass

    async def _resolve_image_models(self, template: dict, mode: str, engine: str | None = None) -> dict:
        engine = engine or template["engine"]
        if mode == "sdxl_forced":
            engine = "sdxl"
        need = required_model_files(template, self.config)
        # 若回退到 sdxl，换成 SDXL 模型文件
        if engine == "sdxl" and template["engine"] != "sdxl":
            from .templates import MODEL_FACTS

            facts = MODEL_FACTS["sdxl_base"]
            need = [{"role": "checkpoint", "filename": self.config.get("comfyui.model_files.sdxl_checkpoint") or facts["files"]["checkpoint"], "folder": "checkpoints", "label": facts["label"]}]
        if not need:
            raise JobError("模板没有配置模型")
        out: dict[str, Any] = {"label": need[0]["label"], "engine": engine}
        missing: list[str] = []
        if engine == "sdxl":
            role = need[0]
            choices = await self.comfy.choices("CheckpointLoaderSimple", "ckpt_name")
            name = role["filename"]
            if choices:
                if name in choices:
                    ckpt = name
                else:
                    # 自动匹配已安装的 SDXL
                    low = [c for c in choices if "sdxl" in c.lower() or "xl" in c.lower() or "animagine" in c.lower()]
                    if low:
                        ckpt = low[0]
                        preferred = name.lower()
                        for c in low:
                            if any(tok in c.lower() for tok in preferred.split(".")[0].split("_")[:2]):
                                ckpt = c
                                break
                    else:
                        raise JobError(f"没找到模板需要的 checkpoint「{name}」。已安装：{', '.join(choices[:8]) or '无'}。请到「模型中心 → 模型清单」下载，或在「设置 → 模型文件名」填你本机的文件名。")
            else:
                ckpt = name
                out["note"] = "未能从 ComfyUI 读取已安装列表，直接使用设置里的文件名（未验证）"
            out["checkpoint"] = ckpt
            out["label"] = f"SDXL：{ckpt}"
        elif engine == "flux2_klein":
            mapping = [("unet", "UNETLoader", "unet_name"), ("clip", "CLIPLoader", "clip_name"), ("vae", "VAELoader", "vae_name")]
            by_role = {r["role"]: r for r in need}
            for role, node_cls, field in mapping:
                name = by_role[role]["filename"]
                choices = await self.comfy.choices(node_cls, field)
                if choices and name not in choices:
                    # 自动找 klein 相关文件
                    alt = [c for c in choices if (role == "unet" and "klein" in c.lower() and "4b" in c.lower()) or (role == "clip" and "qwen" in c.lower() and "4b" in c.lower()) or (role == "vae" and "flux2" in c.lower())]
                    if alt:
                        name = alt[0]
                    else:
                        missing.append(f"{role}: {name}（放到 models/{by_role[role]['folder']}/）")
                out[role] = name
            if missing:
                raise JobError("缺少 FLUX.2 [klein] 4B 模型文件：" + "；".join(missing) + "。请到「模型中心 → 模型清单」按清单下载（Apache-2.0，不预下载）。")
            out["label"] = "FLUX.2 [klein] 4B"
        elif engine == "flux2_gguf":
            mf = self.config.get("comfyui.model_files") or {}
            want = {
                "unet_gguf": mf.get("flux_gguf_unet") or "flux-2-klein-4b-Q4_K_M.gguf",
                "clip": mf.get("flux_gguf_clip") or "qwen_3_4b.safetensors",
                "vae": mf.get("flux_klein_vae") or "flux2-vae.safetensors",
            }
            probes = {"unet_gguf": ("UnetLoaderGGUF", "unet_name"), "clip": ("CLIPLoader", "clip_name"), "vae": ("VAELoader", "vae_name")}
            missing = []
            for role, name in want.items():
                node_cls, field = probes[role]
                choices = await self.comfy.choices(node_cls, field)
                if choices and name not in choices:
                    alt = [
                        c
                        for c in choices
                        if (role == "unet_gguf" and c.lower().endswith(".gguf"))
                        or (role == "clip" and "qwen" in c.lower())
                        or (role == "vae" and "flux2" in c.lower())
                    ]
                    if alt:
                        name = alt[0]
                    else:
                        missing.append(f"{role}: {name}")
                out[role] = name
            if missing:
                raise JobError(
                    "缺少 FLUX.2 klein GGUF 需要的模型文件：" + "；".join(missing)
                    + "。请把 .gguf 放到 ComfyUI/models/unet/（不是 checkpoints/），文本编码器放 models/text_encoders/，VAE 放 models/vae/。"
                )
            out["clip_gguf"] = str(want["clip"]).lower().endswith(".gguf")
            out["label"] = "FLUX.2 [klein] 4B GGUF：" + str(out.get("unet_gguf", ""))
        elif engine == "zimage_turbo":
            mf = self.config.get("comfyui.model_files") or {}
            want = {
                "unet": mf.get("zimage_unet") or "z_image_turbo_nvfp4.safetensors",
                "clip": mf.get("zimage_clip") or "qwen_3_4b_fp8_mixed.safetensors",
                "vae": mf.get("zimage_vae") or "ae.safetensors",
            }
            probes = {"unet": ("UNETLoader", "unet_name"), "clip": ("CLIPLoader", "clip_name"), "vae": ("VAELoader", "vae_name")}
            missing = []
            for role, name in want.items():
                node_cls, field = probes[role]
                choices = await self.comfy.choices(node_cls, field)
                if choices and name not in choices:
                    alt = [
                        c
                        for c in choices
                        if (role == "unet" and "z_image" in c.lower())
                        or (role == "clip" and "qwen" in c.lower())
                        or (role == "vae" and c.lower().startswith("ae"))
                    ]
                    if alt:
                        name = alt[0]
                    else:
                        missing.append(f"{role}: {name}")
                out[role] = name
            if missing:
                raise JobError(
                    "缺少 Z-Image Turbo 需要的模型文件：" + "；".join(missing)
                    + "（Comfy-Org/z_image_turbo，Apache-2.0）。NVFP4 档是 RTX 50 系 Blackwell 专用；也可换 int8_convrot / bf16 档。"
                )
            out["label"] = "Z-Image Turbo：" + str(out.get("unet", ""))
        return out

    async def _resolve_upscale_model(self) -> str:
        name = self.config.get("comfyui.model_files.upscale_model") or "RealESRGAN_x4plus.pth"
        choices = await self.comfy.choices("UpscaleModelLoader", "model_name")
        if choices:
            if name in choices:
                return name
            for c in choices:
                if "esrgan" in c.lower() or "ultrasharp" in c.lower():
                    return c
            raise JobError(f"没有可用的放大模型（需要 {name}，放在 models/upscale_models/）。默认推荐 RealESRGAN_x4plus.pth（BSD-3-Clause，可商用）。")
        return name

    # ---------- v3.0：节点预检与中文安装指引 ----------
    async def _missing_nodes(self, engine: str) -> list[str]:
        need = ["UnetLoaderGGUF"] if engine == "flux2_gguf" else ["ModelSamplingAuraFlow", "EmptySD3LatentImage"]
        checker = getattr(self.comfy, "has_node", None)
        if checker is None:
            return []  # 假对象/旧门面：不做预检（不误拦）
        missing = []
        for node in need:
            try:
                ok = await checker(node)
            except Exception:
                ok = True  # 预检本身失败时不阻断（日志里另有说明）
            if not ok:
                missing.append(node)
        return missing

    @staticmethod
    def _node_install_hint(engine: str, missing: list[str]) -> str:
        if engine == "flux2_gguf":
            return (
                "未检测到 ComfyUI-GGUF 节点（" + "、".join(missing) + "），已停止提交，绝不盲提交报错。安装步骤：\n"
                "1) ComfyUI Manager 里搜 GGUF 安装 city96/ComfyUI-GGUF；或 git clone https://github.com/city96/ComfyUI-GGUF 到 ComfyUI/custom_nodes/；\n"
                "2) 便携版执行 .\\python_embeded\\python.exe -s -m pip install -r .\\ComfyUI\\custom_nodes\\ComfyUI-GGUF\\requirements.txt；\n"
                "3) 重启 ComfyUI；4) 把 .gguf 放到 ComfyUI/models/unet/（不是 checkpoints/），文本编码器放 models/text_encoders/，VAE 放 models/vae/。"
            )
        return (
            "ComfyUI 版本过旧或缺节点（" + "、".join(missing) + "），Z-Image Turbo 需要带 Z-Image 模板的核心节点，已停止提交。\n"
            "请更新 ComfyUI 到含 Z-Image 模板的版本（约 v0.36+，2026-12 最新 v0.50），重启后再试。"
        )

    async def _build_image_workflow(self, *, engine: str, mode: str, template: dict, model_info: dict, cur: dict, prompt: str, negative: str, seed: int, image_name: str, mask_name: str, filename_prefix: str = "LVStudio", loras: list[dict] | None = None) -> dict:
        lora = cur.get("lora") or None
        lora_strength = float(cur.get("lora_strength") or 0.7)
        if engine == "sdxl":
            ckpt = model_info["checkpoint"]
            cur = auto_tune_for_checkpoint(ckpt, cur)
            common = dict(checkpoint=ckpt, prompt=prompt, negative=negative, seed=seed, steps=cur["steps"], cfg=cur["cfg"], sampler=cur["sampler"], scheduler=cur["scheduler"], filename_prefix=filename_prefix, lora=lora, lora_strength=lora_strength, loras=loras, tiled_vae=bool(cur.get("tiled_vae")))
            if mode in ("txt2img", "sdxl_forced"):
                return build_sdxl_txt2img(width=cur["width"], height=cur["height"], **common)
            if mode == "img2img":
                return build_sdxl_img2img(image_name=image_name, denoise=float(cur.get("denoise", 0.6)), **common)
            if mode == "inpaint":
                return build_sdxl_inpaint(image_name=image_name, mask_name=mask_name, **common)
            raise JobError(f"SDXL 不支持的模式：{mode}")
        if engine == "flux2_klein":
            if mode == "txt2img":
                return build_flux2_txt2img(unet=model_info["unet"], clip=model_info["clip"], vae=model_info["vae"], prompt=prompt, width=cur["width"], height=cur["height"], seed=seed, steps=cur["steps"], cfg=cur["cfg"], filename_prefix=filename_prefix, loras=loras, tiled_vae=bool(cur.get("tiled_vae")))
            if mode == "img2img":
                return build_flux2_img2img(unet=model_info["unet"], clip=model_info["clip"], vae=model_info["vae"], image_name=image_name, prompt=prompt, seed=seed, steps=cur["steps"], cfg=cur["cfg"], denoise=float(cur.get("denoise", 0.65)), filename_prefix=filename_prefix, loras=loras)
            raise JobError(f"FLUX.2 klein 不支持的模式：{mode}")
        if engine == "flux2_gguf":
            if mode != "txt2img":
                raise JobError("FLUX.2 klein GGUF 目前只支持文生图（图生图/局部重绘请用 SDXL 或 FLUX.2 klein 标准档）")
            return build_flux2_gguf_txt2img(
                unet_gguf=model_info["unet_gguf"],
                clip=model_info["clip"],
                vae=model_info["vae"],
                prompt=prompt,
                width=cur["width"],
                height=cur["height"],
                seed=seed,
                steps=min(int(cur["steps"] or 4), 8),
                cfg=1.0,
                filename_prefix=filename_prefix,
                loras=loras,
                clip_gguf=bool(model_info.get("clip_gguf")),
            )
        if engine == "zimage_turbo":
            if mode != "txt2img":
                raise JobError("Z-Image Turbo 目前只支持文生图（官方模板只有 T2I；图生图请等本机实测后再开）")
            return build_zimage_turbo_txt2img(
                unet=model_info["unet"],
                clip=model_info["clip"],
                vae=model_info["vae"],
                prompt=prompt,
                width=cur["width"],
                height=cur["height"],
                seed=seed,
                steps=8,
                cfg=1.0,
                filename_prefix=filename_prefix,
            )
        raise JobError(f"未知引擎：{engine}")

    async def _run_comfy_workflow(self, job: Job, workflow: dict, timeout: float = 900.0) -> dict:
        client = self.comfy.client
        prompt_id = await client.submit(workflow)
        job.add_event("submitted", prompt_id=prompt_id)

        def on_progress(ev: dict) -> None:
            if ev.get("type") == "progress":
                job.progress = float(ev.get("percent", 0)) * 0.95
                job.message = f"采样进度 {ev.get('value')}/{ev.get('max')}"
            job.add_event("progress", **ev)

        try:
            entry = await client.wait(prompt_id, timeout=timeout, poll_interval=1.0, on_progress=on_progress, cancel_event=job.cancel_event)
            return entry
        except ComfyOOMError:
            raise
        except ComfyError as exc:
            if "用户已取消" in str(exc) or job.cancel_event.is_set():
                raise JobCancelled()
            raise JobError(exc.message)

    # ---------- 生视频 ----------
    def submit_video(self, req: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind="video", stage="排队中")
        self.jobs[job.id] = job
        self.tasks[job.id] = asyncio.create_task(self._run_video(job, req))
        return job

    async def _run_video(self, job: Job, req: dict) -> None:
        t0 = time.time()
        job.started_at = t0
        tmp_input = None
        acquired = False
        try:
            job.status = "running"
            job.stage = "准备参数"
            vcfg = self.config.get("video", {})
            mode = req.get("mode") or "t2v"
            resolution = str(req.get("resolution") or vcfg.get("resolution") or "832x480").lower()
            try:
                w, h = [int(x) for x in resolution.split("x")[:2]]
            except Exception:
                w, h = 832, 480
                resolution = "832x480"
            frames = int(req.get("frames") or vcfg.get("frames") or 124)
            steps = int(req.get("steps") or vcfg.get("steps") or 8)
            fps = req.get("fps") or vcfg.get("fps") or 24
            model_type = req.get("model_type") or vcfg.get("model_type") or "minimax_h3_fl2va_pruned"
            draft = bool(req.get("draft_preview", False))
            refine_2x = bool(req.get("refine_2x", False))
            if draft and not refine_2x:
                # 草稿快速预览：640×384 / 81 帧 / 4 步
                dp = draft_params({"resolution": resolution, "width": w, "height": h, "frames": frames, "steps": steps})
                resolution, w, h, frames, steps = dp["resolution"], dp["width"], dp["height"], dp["frames"], dp["steps"]
            elif refine_2x:
                # 2× 细化：把草稿档升到正式档（默认 2× 草稿分辨率，封顶 1280×720）
                rp = refine_params({"resolution": resolution, "width": w, "height": h, "frames": frames, "steps": steps})
                resolution, w, h, frames, steps = rp["resolution"], rp["width"], rp["height"], rp["frames"], rp["steps"]
            # v4.3.0：FastH3-Omni pruned 固定 8 步蒸馏（16 步实测无效）→ 后端写死 8 步
            steps_locked = is_fasth3_omni_model(model_type)
            steps_requested = steps
            if steps_locked:
                steps = FASTH3_OMNI_FIXED_STEPS
            # v4.3.0：视频 LoRA 走 activated_loras（不是 loras）；默认目录 loras/minimax_h3/
            raw_loras = req.get("activated_loras")
            if not raw_loras:
                raw_loras = req.get("loras")
            video_loras = normalize_wangp_loras(raw_loras if isinstance(raw_loras, list) else None)
            seed = req.get("seed")
            prompt = (req.get("prompt") or "").strip()
            if not prompt:
                raise JobError("请写视频提示词")
            # 通配符展开（v4.0.0）：种子缺省沿用本次任务种子（或 0），可复现
            wc = req.get("wildcards") if isinstance(req.get("wildcards"), dict) else None
            wc_exp = None
            if wc:
                try:
                    wc_exp = wildcards.expand_for_prompt(
                        prompt, wc, libs=self._wildcard_libs(), default_seed=int(seed) if seed not in (None, "") else 0
                    )
                except wildcards.WildcardError as exc:
                    raise JobError(f"通配符展开失败：{exc}")
                if wc_exp and wc_exp.get("results"):
                    prompt = wc_exp["results"][0]
                    job.changes.append(f"通配符已展开（{wc_exp['mode']}，seed {wc_exp['seed']}）：{prompt[:100]}")
            gen_cfg = self.config.get("generation", {})
            if bool(gen_cfg.get("auto_translate_zh", True)) and req.get("translate", True) is not False:
                from .prompt_tools import zh_to_en

                tr = zh_to_en(prompt, online=bool(gen_cfg.get("online_translate", False)))
                if tr.get("text"):
                    prompt = tr["text"]
            image_path = None
            inp_dir = self.config.temp_dir / "inputs"
            if mode == "i2v":
                if not req.get("image_b64"):
                    raise JobError("图生视频需要上传一张首帧图片")
                img_bytes = base64.b64decode(_strip_data_url(req["image_b64"]))
                inp_dir.mkdir(parents=True, exist_ok=True)
                tmp_input = inp_dir / f"i2v_{job.id}.png"
                tmp_input.write_bytes(img_bytes)
                image_path = str(tmp_input)
            # v2.0：Ref2VA 参考图（角色设定图等）；v4.1.0 识别 fasth3_omni / omni / fasth3
            ref_paths: list[str] = []
            is_ref2va = is_ref2va_model(model_type)
            if is_ref2va and req.get("ref_images_b64"):
                inp_dir.mkdir(parents=True, exist_ok=True)
                for i, rb in enumerate(req.get("ref_images_b64") or []):
                    if not rb:
                        continue
                    rp = inp_dir / f"ref_{job.id}_{i}.png"
                    rp.write_bytes(base64.b64decode(_strip_data_url(rb)))
                    ref_paths.append(str(rp))
            feature_plan = resolve_video_feature_plan(
                req,
                detect_wangp_version(self.config.get("wangp.path", "")),
                config_profile=self.config.get("video.profile"),
            )
            if feature_plan.get("degraded"):
                for d in feature_plan["degraded"]:
                    job.changes.append(d)
            for hnt in feature_plan.get("hints") or []:
                job.changes.append(f"建议在 WanGP 界面设置：{hnt['title']} → {hnt['where']}（需 WanGP v{hnt['min_version']}+，未验证等本机实测）")
            params: dict[str, Any] = {
                "resolution": resolution,
                "width": w,
                "height": h,
                "frames": frames,
                "steps": steps,
                "steps_locked": steps_locked,
                "low_vram": bool(req.get("low_vram", False)),
                "low_vram_level": 0,
                "profile": feature_plan.get("profile"),
                "draft": draft,
                "refine_2x": refine_2x,
                "activated_loras": [dict(it) for it in video_loras],
            }
            job.params = {"mode": mode, "model_type": model_type, "seed": seed, "prompt": prompt, "params": params, "feature_plan": feature_plan, "draft": draft, "refine_2x": refine_2x, "steps_locked": steps_locked, "steps_requested": steps_requested, "activated_loras": [dict(it) for it in video_loras]}
            if steps_locked and steps_requested != FASTH3_OMNI_FIXED_STEPS:
                job.changes.append(f"FastH3-Omni pruned 步数写死 {FASTH3_OMNI_FIXED_STEPS} 步（固定 8 步蒸馏；收到 {steps_requested} 步已忽略）")
            if video_loras:
                lora_txt = "、".join(f"{it['name']}@{it['strength']:g}" for it in video_loras)
                job.changes.append(f"WanGP 视频 LoRA（activated_loras）：{lora_txt}；默认目录 {resolve_wangp_lora_dir(self.config, model_type)}")
            if wc_exp:
                job.params["wildcard"] = {k: wc_exp.get(k) for k in ("mode", "seed", "index", "source", "results", "unresolved")}

            job.stage = "显存互斥检查"
            try:
                notes = await self.build_mutex().acquire("video", count=True)
                acquired = True
                for n in notes:
                    if n:
                        job.changes.append(n)
            except GpuBusyError as exc:
                raise JobError(str(exc))

            if not self.wangp.available():
                raise JobError("WanGP 未就绪：请在「设置」填写 WanGP 文件夹（里面应有 wgp.py），或确认其 Python 路径。")

            out_temp = self.config.temp_dir / "wangp_out" / job.id
            out_temp.mkdir(parents=True, exist_ok=True)
            client = self.wangp.client()
            vram_before = self.gpu_monitor.query()
            job.params["vram_before"] = vram_before

            async def attempt_fn(cur: dict) -> WanGPResult:
                job.status = "running"
                job.stage = "WanGP 生成中"
                settings = build_settings(
                    prompt,
                    model_type=model_type,
                    resolution=f"{cur['width']}x{cur['height']}",
                    frames=cur["frames"],
                    steps=cur["steps"],
                    fps=fps,
                    image_path=image_path,
                    seed=int(seed) if seed not in (None, "") else None,
                    low_vram=bool(cur.get("low_vram")),
                    ref_images=ref_paths or None,
                    image_prompt_type=req.get("image_prompt_type"),
                    video_prompt_type=req.get("video_prompt_type") or ("I" if ref_paths else None),
                    activated_loras=cur.get("activated_loras") or None,
                )

                def on_prog(ev: dict) -> None:
                    if ev.get("type") == "progress":
                        job.progress = float(ev.get("percent", 0)) * 0.95
                        job.message = f"{ev.get('phase', '')} {ev.get('detail', '')}（{ev.get('current')}/{ev.get('total')}）"
                    job.add_event("progress", **ev)

                # OOM 重试时 profile 跟着 low_vram_level 升级：4/0 → 4.5 → 5
                eff_profile = normalize_profile(cur.get("profile"))
                lvl = int(cur.get("low_vram_level") or 0)
                if lvl >= 2:
                    eff_profile = "5"
                elif lvl >= 1 and eff_profile not in ("4.5", "5"):
                    eff_profile = "4.5"

                res = await client.run(
                    settings,
                    out_temp,
                    work_temp_dir=self.config.temp_dir,
                    low_vram_level=int(cur.get("low_vram_level") or 0),
                    profile=eff_profile,
                    on_progress=on_prog,
                    cancel_event=job.cancel_event,
                    timeout=float(req.get("timeout") or 3600),
                )
                if res.cancelled or job.cancel_event.is_set():
                    raise JobCancelled()
                if res.oom and not res.success:
                    raise ComfyOOMError("CUDA out of memory（WanGP 显存不足）")
                if not res.success:
                    tr = error_translator.summarize((res.error or "") + "\n" + "\n".join(res.log_lines[-20:]))
                    if tr and tr.get("is_oom"):
                        raise ComfyOOMError("CUDA out of memory（WanGP 显存不足）")
                    # v4.1.0：job error 保留真实 traceback 最后 40 行，不再只留一行 nanobind 噪音
                    detail = (res.error or "").strip()
                    tail = format_failure_detail(res.log_lines or [], max_lines=40, max_chars=4000)
                    if tail:
                        low_detail = detail.lower()
                        last_line = tail.splitlines()[-1].strip() if tail.splitlines() else ""
                        if not detail or "nanobind.readthedocs.io" in low_detail or "refleaks" in low_detail:
                            detail = tail
                        elif last_line and last_line not in detail:
                            detail = (detail + "\n--- WanGP 日志末尾 ---\n" + tail)[:4000]
                    raise JobError(detail or f"WanGP 失败（退出码 {res.returncode}）")
                return res

            async def on_change(attempt_no: int, changes: list[str], new_params: dict) -> None:
                job.status = "retrying"
                job.stage = f"爆显存 → 第 {attempt_no} 次自动降参重试"
                text = f"第 {attempt_no} 次重试：" + "；".join(changes)
                job.changes.append(text)
                job.message = text
                job.add_event("retry", attempt=attempt_no, changes=changes)

            outcome = await run_with_oom_retry_async(attempt_fn, params, "video", max_retries=3, on_change=on_change)
            job.attempts = [a.to_dict() for a in outcome.attempts]
            for c in outcome.changes_log:
                if c not in job.changes:
                    job.changes.append(c)
            if not outcome.success:
                # 用户取消时 attempt_fn 抛 JobCancelled，会被重试循环当成普通异常吞掉；
                # 这里必须看 cancel_event，把任务标为 cancelled 而不是 failed（v4.0.0 修复）
                if job.cancel_event.is_set():
                    raise JobCancelled()
                raise JobError(outcome.error or "视频生成失败")
            res: WanGPResult = outcome.result
            final_params = outcome.final_params
            if not res.output_files:
                raise JobError("WanGP 已结束但没有找到输出视频文件（请检查 WanGP 输出目录与日志）")
            files = [{"filename": Path(p).name, "path": p} for p in res.output_files]
            duration = time.time() - t0
            record = {
                "prompt": prompt,
                "original_prompt": req.get("prompt", ""),
                "style_id": req.get("style_id") or "video_default",
                "template_name": req.get("template_name") or "生视频",
                "mode": mode,
                "engine": "wangp",
                "model": model_type,
                "seed": seed,
                "params": final_params,
                "initial_params": params,
                "changes": list(job.changes),
                "attempts": job.attempts,
                "duration_s": round(duration, 2),
                "wildcard": (job.params or {}).get("wildcard"),
                "unverified": True,
                "feature_plan": feature_plan,
                "draft": draft,
                "refine_2x": refine_2x,
                "steps_locked": steps_locked,
                "activated_loras": [dict(it) for it in video_loras],
                "note": "未验证，等本机实测：WanGP CLI(--process settings.json) 路径需本机核对",
            }
            saved = self.gallery.save_outputs("video", files, record)
            vram = self.gpu_monitor.query()
            self.prefs.record_run(
                "video",
                record["style_id"],
                duration,
                vram_free_mb=vram.get("free_mb") if vram.get("available") else None,
                vram_used_mb=vram.get("used_mb") if vram.get("available") else None,
                size=f"{final_params['width']}x{final_params['height']}",
                retries=max(0, len(outcome.attempts) - 1),
                success=True,
                oom=False,
            )
            job.result = {"items": saved["items"], "record": record, "log_tail": res.log_lines[-30:], "feature_plan": feature_plan, "stats": self.prefs.run_stats_summary("video", record["style_id"])}
            job.progress = 100.0
            job.status = "done"
            job.stage = "完成"
            job.message = "视频生成完成"
            job.finished_at = time.time()
        except (JobCancelled, asyncio.CancelledError):
            job.status = "cancelled"
            job.stage = "已取消"
            job.message = "任务已取消"
            job.finished_at = time.time()
        except Exception as exc:
            job.status = "failed"
            job.stage = "出错"
            job.error = str(exc)
            tr = error_translator.summarize(str(exc))
            job.error_zh = tr
            job.message = (tr["title"] + "：" + tr["reason"]) if tr else f"生成失败：{exc}"
            job.finished_at = time.time()
            try:
                vram_f = self.gpu_monitor.query()
                self.prefs.record_run(
                    "video",
                    str((job.params or {}).get("mode") or "video"),
                    time.time() - t0,
                    vram_free_mb=vram_f.get("free_mb") if vram_f.get("available") else None,
                    vram_used_mb=vram_f.get("used_mb") if vram_f.get("available") else None,
                    success=False,
                    oom=bool(error_translator.is_oom_text(str(exc))),
                )
            except Exception:
                pass
        finally:
            try:
                if acquired:
                    await self.build_mutex().release("video", count=True)
            except Exception:
                pass
            if tmp_input is not None:
                try:
                    tmp_input.unlink()  # 只删除工作台自己刚创建的临时输入图
                except Exception:
                    pass
            for rp in (locals().get("ref_paths") or []):
                try:
                    Path(rp).unlink()
                except Exception:
                    pass


def _variant_params(params: dict, engine: str) -> dict:
    """A/B 对比：B 组提高步数/微调 CFG（同种子，便于比较参数差异）。"""
    v = dict(params)
    if engine == "flux2_klein":
        v["steps"] = int(params.get("steps", 4)) + 2
        v["cfg"] = round(float(params.get("cfg", 1.0)) + 0.5, 2)
    else:
        v["steps"] = int(params.get("steps", 20)) + 6
        v["cfg"] = round(float(params.get("cfg", 5.0)) * 1.15, 2)
    return v


def _strip_data_url(b64: str) -> str:
    if "," in b64 and b64.strip().startswith("data:"):
        return b64.split(",", 1)[1]
    return b64
