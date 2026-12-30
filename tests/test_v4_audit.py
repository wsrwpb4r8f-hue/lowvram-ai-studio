"""v4.0.0 审计回归测试：每条对应 AUDIT_V4.md 里一个真实 Bug 的回归保护。"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import doctor, storyboard
from app.audio_pipeline import AudioPipeline, AudioRegistry
from app.comfy_client import ComfyClient
from app.config import Config
from app.gallery import GalleryStore
from app.gpu_mutex import GpuMutex
from app.grid_matrix import GridMatrixRunner, GridStore, build_matrix
from app.jobs import ComfyFacade, JobManager
from app.lora_library import LoraLibrary
from app.model_center import ModelCenter
from app.preferences import PreferenceStore
from app.processes import ProcessManager
from app.server import AppContext, create_app
from app.video_post import PostError, VideoPostProcessor, VideoPostQueue
from app.wangp_client import WanGPResult
from app.workflows import normalize_loras

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


# ============================================================
# 1) gpu_mutex 引用计数：同类型并发持有，最后一个 release 才清空
# ============================================================
async def test_gpu_mutex_counted_holders_keep_current_until_last_release():
    m = GpuMutex()
    await m.acquire("image", count=True)
    await m.acquire("image", count=True)
    assert m.current == "image"
    await m.release("image", count=True)
    assert m.current == "image"  # 另一个生图任务还在跑，不能被提前释放
    await m.release("image", count=True)
    assert m.current is None
    # 旧语义（count=False）保持不变：幂等获取 + 一次释放即清空
    await m.acquire("image")
    await m.acquire("image")
    await m.release("image")
    assert m.current is None


# ============================================================
# 2) JobManager：提前失败的任务不能替正在跑的任务释放显存互斥
# ============================================================
class _SlowComfyClient:
    def __init__(self, facade):
        self.facade = facade
        self.n = 0

    async def submit(self, wf):
        self.n += 1
        return f"p{self.n}"

    async def wait(self, pid, **kw):
        await asyncio.sleep(0.25)
        return {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        return f"{subfolder}/{filename}"

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class _SlowComfy:
    def __init__(self):
        self.client = _SlowComfyClient(self)
        self.choices_map = {
            "UNETLoader": ["flux-2-klein-4b-fp8.safetensors"],
            "CLIPLoader": ["qwen_3_4b.safetensors"],
            "VAELoader": ["flux2-vae.safetensors"],
            "CheckpointLoaderSimple": ["sd_xl_base_1.0.safetensors"],
        }

    async def is_alive(self):
        return True

    async def ensure_ready(self):
        return None

    async def free(self):
        return None

    async def stop_if_owned(self):
        return False

    async def restart_with_reserve(self, g):
        return False

    async def choices(self, node_cls, field):
        return self.choices_map.get(node_cls, [])


class _NoGpu:
    def query(self):
        return {"available": False, "gpus": [], "free_mb": None, "used_mb": None}

    def free_mb(self):
        return None


class _NoWangP:
    def available(self):
        return False

    def client(self):  # pragma: no cover
        raise RuntimeError("no")


async def _wait(job, timeout=5.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.01)
    return job


async def test_early_failed_job_does_not_release_running_jobs_mutex(cfg):
    comfy = _SlowComfy()
    mutex = GpuMutex()
    jm = JobManager(cfg, comfy, _NoWangP(), mutex, PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _NoGpu())
    job_a = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "seed": 1})
    for _ in range(100):
        if mutex.current == "image":
            break
        await asyncio.sleep(0.01)
    assert mutex.current == "image"
    # B 在 acquire 之前就失败（未知模板 → KeyError → job failed）
    job_b = jm.submit_image({"template_id": "no_such_template", "prompt": "x"})
    await _wait(job_b)
    assert job_b.status == "failed"
    assert mutex.current == "image", "提前失败的任务不应释放别的任务持有的显存互斥"
    await _wait(job_a)
    assert job_a.status == "done", job_a.error
    assert mutex.current is None


# ============================================================
# 3) 生视频取消：应为 cancelled 而不是 failed
# ============================================================
class _CancelWangP:
    def available(self):
        return True

    def client(self):
        return self

    async def run(self, settings, out_dir, **kw):
        ev = kw.get("cancel_event")
        if ev is not None:
            await ev.wait()
        return WanGPResult(False, 130, cancelled=True, error="")


async def test_video_cancel_marks_cancelled_not_failed(cfg):
    jm = JobManager(cfg, _SlowComfy(), _CancelWangP(), GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _NoGpu())
    job = jm.submit_video({"prompt": "ocean waves", "mode": "t2v", "seed": 3})
    for _ in range(200):
        if job.status == "running" and job.stage.startswith("WanGP"):
            break
        await asyncio.sleep(0.01)
    assert jm.cancel_job(job.id) is True
    await _wait(job)
    assert job.status == "cancelled", f"取消的生视频任务应标为 cancelled，实际 {job.status} / {job.message}"
    assert job.stage == "已取消"


# ============================================================
# 4) storyboard.make_scene 运算符优先级：第 6 镜起显式景别不能被覆盖
# ============================================================
def test_make_scene_keeps_explicit_shot_type_after_index_5():
    sc = storyboard.make_scene("[特写] 她抬起头看向远方", 5, 100)
    assert sc["shot_type"] == "特写"
    default6 = storyboard.make_scene("镜头里只有风", 6, 100)
    assert default6["shot_type"] == "中景"


# ============================================================
# 5) 非法 id 不再 500：storyboard / grid 返回 404
# ============================================================
def test_invalid_ids_return_404_not_500(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    with TestClient(app) as c:
        assert c.get("/api/v2/storyboard/projects/!!!").status_code == 404
        assert c.get("/api/v2/storyboard/projects/..").status_code == 404
        assert c.delete("/api/v2/storyboard/projects/!!!").status_code == 404
        assert c.get("/api/v2/grid/runs/!!!").status_code == 404
        assert c.delete("/api/v2/grid/runs/!!!").status_code == 404
        assert c.post("/api/v2/grid/runs/!!!/run").status_code == 404
        assert c.post("/api/v2/grid/runs/!!!/html").status_code == 404


# ============================================================
# 6) video_post 队列默认输出在成品目录内
# ============================================================
def test_video_post_queue_default_output_inside_output_root(cfg, tmp_path):
    proc = VideoPostProcessor(cfg, comfy_caps_fn=lambda: {})
    q = VideoPostQueue(cfg.data_dir, processor=proc)
    src = tmp_path / "outside_source.mp4"
    src.write_bytes(b"VIDEO")
    item = q.add({"source": str(src), "ops": [{"op": "trim", "duration": 1}]})
    out = Path(item["output"])
    assert str(proc.output_root.resolve()) in str(out.resolve())
    assert "/post/" in str(out).replace("\\", "/")


def test_video_post_queue_rejects_output_outside_root(cfg, tmp_path):
    proc = VideoPostProcessor(cfg, comfy_caps_fn=lambda: {})
    q = VideoPostQueue(cfg.data_dir, processor=proc)
    src = cfg.output_dir / "clip.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"V")
    with pytest.raises(PostError):
        q.add({"source": str(src), "ops": [{"op": "trim", "duration": 1}], "output": "/etc/evil.mp4"})
    with pytest.raises(PostError):
        q.add({"source": str(src), "ops": [{"op": "trim", "duration": 1}], "output": str(cfg.output_dir / ".." / "evil.mp4")})


# ============================================================
# 7) 矩阵 LoRA 轴：前端传 {name, strength} 对象不能被字符串化成 dict
# ============================================================
def test_grid_lora_axis_accepts_dict_items(tmp_path):
    m = build_matrix({"lora": [{"name": "style_a.safetensors", "strength": 0.7}, "style_b.safetensors"]})
    assert [c["lora"] for c in m["cells"]] == ["style_a.safetensors", "style_b.safetensors"]
    runner = GridMatrixRunner(GridStore(tmp_path), image_fn=lambda r: {"ok": True})
    run = {"prompt": "cat", "aspect": "1:1", "template_id": "realistic", "wildcard": {"mode": "off"}}
    req = runner._request_for(run, m["cells"][0])
    assert req["loras"] == ["style_a.safetensors"]


def test_grid_resume_resets_leftover_running_cells(tmp_path):
    store = GridStore(tmp_path)
    runner = GridMatrixRunner(store, image_fn=lambda r: {"ok": True, "path": str(tmp_path / "x.png")})
    run = runner.create({"steps": [8, 16]}, prompt="a cat")
    run["cells"][0]["status"] = "running"  # 模拟崩溃残留
    store.save(run)
    res = asyncio.run(runner.run(run["id"]))
    assert res["ok"] and res["done"] == 2


# ============================================================
# 8) gallery.save_outputs：seed 进文件名前必须清洗
# ============================================================
def test_gallery_save_outputs_sanitizes_seed(tmp_path):
    g = GalleryStore(tmp_path / "成品", tmp_path / "数据")
    res = g.save_outputs("image", [{"filename": "a.png", "data": b"IMG"}], {"style_id": "realistic", "seed": "../../evil"})
    p = Path(res["items"][0]["path"]).resolve()
    root = (tmp_path / "成品").resolve()
    assert root in p.parents, "seed 里的 .. / 不能造成路径穿越"
    assert ".." not in p.name


# ============================================================
# 9) processes：并发/重复 start 不会拉起两个 ComfyUI 子进程
# ============================================================
class _FakeProc:
    _next_pid = 100

    def __init__(self):
        _FakeProc._next_pid += 1
        self.pid = _FakeProc._next_pid
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode or 0

    def kill(self):
        self.returncode = -9


def test_process_start_does_not_spawn_duplicate_comfy(cfg, tmp_path):
    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("print('x')", encoding="utf-8")
    cfg.set("comfyui.path", str(comfy_dir))
    import sys as _sys

    cfg.set("comfyui.python", _sys.executable)  # v4.1.0：不再静默回退，显式指定沙盒 Python
    spawned = []

    def popen_factory(cmd, **kw):
        spawned.append(cmd)
        time.sleep(0.05)
        return _FakeProc()

    pm = ProcessManager(cfg, tmp_path / "logs", popen_factory=popen_factory, port_checker=lambda h, p: False)
    threads = [threading.Thread(target=pm.start, args=("comfyui",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    pm.start("comfyui")
    assert len(spawned) == 1, f"重复/并发 start 只应拉起一个子进程，实际 {len(spawned)}"
    pm.stop("comfyui")


# ============================================================
# 10) audio voiceover：中间有无台词的镜头时，后面镜头的配音不能错位
# ============================================================
async def test_voiceover_alignment_when_earlier_scene_has_no_subtitle(cfg, monkeypatch):
    proj = storyboard.new_project(title="对齐测试", script="第一镜\n第二镜", max_shots=2)
    assert len(proj["scenes"]) == 2
    proj["scenes"][0]["subtitle"] = ""
    proj["scenes"][0]["duration_s"] = 4.0
    proj["scenes"][1]["subtitle"] = "第二句台词"
    proj["scenes"][1]["duration_s"] = 5.0
    proj["output"]["transition"] = "fade"
    proj["output"]["transition_duration"] = 0.5

    reg = AudioRegistry(cfg)
    reg.resolve_tts = lambda backend="auto": "custom_command"

    async def fake_synth(text, out_path, **kw):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"RIFF" + b"0" * 2048)
        return {"ok": True, "path": str(out_path), "duration_s": 1.0, "backend": "custom_command"}

    reg.synthesize = fake_synth
    pipe = AudioPipeline(cfg, registry=reg)
    captured = {}

    def fake_build(plan, total_s, out_path):
        captured["plan"] = plan
        Path(out_path).write_bytes(b"RIFF" + b"0" * 2048)
        return {"ok": True, "path": str(out_path), "command": ""}

    monkeypatch.setattr(pipe, "build_voice_track", fake_build)
    res = await pipe.voiceover(proj, out_dir=cfg.data_dir / "vo_align")
    assert res["ok"] is True, res
    assert captured["plan"], "应生成配音片段"
    # 第二镜在时间轴上从 4.0 - 0.5 = 3.5s 开始（不是第一镜的 0.0s）
    assert captured["plan"][0]["start"] == pytest.approx(3.5, abs=1e-6)


def test_build_mix_command_does_not_reference_missing_original_audio(cfg):
    pipe = AudioPipeline(cfg)
    cmd = pipe.build_mix_command("v.mp4", "o.mp4", voice_path="voice.wav", bgm_path="bgm.wav", keep_original=True, has_original_audio=False)
    joined = " ".join(cmd)
    assert "[0:a]" not in joined, "源视频没有音轨时不能引用 [0:a]"
    assert "[1:a]" in joined


# ============================================================
# 11) doctor：rollback / restore_env_command 拦截 backup_id 路径穿越
# ============================================================
def test_doctor_backup_id_path_traversal_blocked(cfg, tmp_path):
    outside = tmp_path / "outside_backup"
    outside.mkdir()
    (outside / "manifest.json").write_text(json.dumps({"files": [{"original": str(tmp_path / "victim.txt"), "backup": str(tmp_path / "evil.txt")}]}), encoding="utf-8")
    (outside / "pip_freeze_before.txt").write_text("torch==2.0.0\n", encoding="utf-8")
    (tmp_path / "evil.txt").write_text("pwned", encoding="utf-8")
    (tmp_path / "victim.txt").write_text("origin", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        doctor.rollback(cfg, "../outside_backup")
    with pytest.raises(FileNotFoundError):
        doctor.rollback(cfg, str(outside))
    with pytest.raises(FileNotFoundError):
        doctor.restore_env_command("../outside_backup", cfg)
    assert (tmp_path / "victim.txt").read_text(encoding="utf-8") == "origin"


# ============================================================
# 12) doctor：更新组件时 git pull 必须在组件目录里跑
# ============================================================
def test_doctor_component_update_runs_git_pull_in_component_dir(cfg, tmp_path):
    comp = tmp_path / "ComfyUI"
    (comp / ".git").mkdir(parents=True)
    (comp / ".git" / "HEAD").write_text("abcdef1234567890\n", encoding="utf-8")
    cfg.set("comfyui.path", str(comp))
    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res = doctor.run_component_update(cfg, "comfyui", runner=runner)
    assert res["ok"] is True
    git_calls = [kw for cmd, kw in calls if cmd[:2] == ["git", "pull"]]
    assert git_calls and git_calls[0].get("cwd") == str(comp)


# ============================================================
# 13) doctor：ComfyUI v0.47.0 起 --disable-api-nodes 弃用
# ============================================================
def test_doctor_flags_deprecated_disable_api_nodes(cfg):
    p = doctor.parse_comfy_extra_args(["--disable-api-nodes", "--offline"])
    assert p["deprecated_disable_api_nodes"] is True
    assert doctor.parse_comfy_extra_args(["--fast-disk"])["deprecated_disable_api_nodes"] is False
    cfg.set("comfyui.extra_args", ["--disable-api-nodes"])
    probes = {
        "torch": lambda py: {"error": "no"},
        "port_open": lambda h, p: False,
        "pagefile": lambda: {"available": False, "note": "x"},
        "long_paths": lambda: {"available": False, "note": "x"},
        "admin": False,
        "ram_mb": 32768,
        "storage": lambda p: {"kind": "nvme", "detail": ""},
        "runner": lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr=""),
    }
    checks = {c["id"]: c for c in doctor.run_checks(cfg, probes=probes)}
    assert checks["comfy_cli_flags"]["status"] == "warn"
    assert "--disable-api-nodes" in checks["comfy_cli_flags"]["detail"]
    assert "--disable-partner-nodes" in checks["comfy_cli_flags"]["suggestion"]


def test_diagnostic_bundle_redacts_posix_home_paths(cfg):
    checks = [{"id": "paths", "name": "路径规范", "status": "warn", "detail": "ComfyUI 路径 /home/alice/ComfyUI 和 /Users/bob/Comfy", "suggestion": "", "severity": "warn"}]
    bundle = doctor.build_diagnostic_bundle(cfg, checks)
    s = json.dumps(bundle, ensure_ascii=False)
    assert "alice" not in s and "bob" not in s
    assert "/home/***/ComfyUI" in s


# ============================================================
# 14) LoRA 强度非数字：validate-stack 不 500；normalize_loras 不崩
# ============================================================
def test_lora_validate_stack_tolerates_non_numeric_strength(cfg):
    lib = LoraLibrary(cfg)
    res = lib.validate_stack([{"name": "a.safetensors", "strength": "abc"}, {"name": "b.safetensors", "strength": None}], "sdxl")
    assert res["ok"] is True
    assert res["items"][0]["strength"] == 0.8
    assert any("不是数字" in w for w in res["warnings"])
    assert normalize_loras([{"name": "x", "strength": "bad"}])[0]["strength"] == 0.8
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        r = c.post("/api/v2/loras/validate-stack", json={"loras": [{"name": "x.safetensors", "strength": "abc"}], "engine": "sdxl"})
        assert r.status_code == 200 and r.json()["ok"] is True


# ============================================================
# 15) model_center：repo_id 与下载 URL 校验
# ============================================================
def test_model_center_rejects_bad_repo_and_url(cfg):
    mc = ModelCenter(cfg)
    with pytest.raises(ValueError):
        mc.hf_model_files("../../etc")
    with pytest.raises(ValueError):
        mc.hf_model_files("a/b?x=1")
    with pytest.raises(ValueError):
        mc.start_download(url="file:///etc/passwd", filename="x.safetensors")
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        assert c.get("/api/models/hf-files", params={"repo": "../evil"}).status_code == 400
        r = c.post("/api/models/download", json={"url": "file:///etc/passwd", "filename": "x.safetensors"})
        assert r.status_code == 400


# ============================================================
# 16) LAN 鉴权中间件覆盖所有 /api 路由（除登录与本机桥接）
# ============================================================
def test_lan_auth_middleware_covers_all_api_routes(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    exempt = {"/api/remote/login"}
    checked = 0
    with TestClient(app, client=("192.168.1.20", 5555)) as ext:
        routes = []
        for r in app.routes:
            orig = getattr(r, "original_router", None)
            if orig is not None:
                routes.extend(getattr(orig, "routes", []))
            else:
                routes.append(r)
        for route in routes:
            path = getattr(route, "path", "")
            methods = getattr(route, "methods", None) or set()
            if not path.startswith("/api") or path in exempt:
                continue
            concrete = path
            while "{" in concrete:
                s = concrete.index("{")
                e = concrete.index("}", s)
                concrete = concrete[:s] + "x" + concrete[e + 1 :]
            for m in sorted(methods & {"GET", "POST", "PUT", "DELETE", "PATCH"}):
                if path.startswith("/api/v2/bridge"):
                    # 桥接有独立鉴权：非回环来源一律 403（绝不能 200）
                    r = ext.request(m, concrete, json={})
                    assert r.status_code in (401, 403, 503), (m, path, r.status_code)
                else:
                    r = ext.request(m, concrete, json={})
                    assert r.status_code == 401, f"{m} {path} 未经过 LAN 鉴权（status={r.status_code}）"
                checked += 1
    assert checked > 60, f"应检查到大量 /api 路由，实际 {checked}"


# ============================================================
# 17) ComfyClient：优先 /api 前缀，旧服务自动回退无前缀
# ============================================================
async def test_comfy_client_api_prefix_and_legacy_fallback():
    seen = []

    def handler_new(request: httpx.Request):
        seen.append(request.url.path)
        if request.url.path == "/api/prompt" and request.method == "POST":
            return httpx.Response(200, json={"prompt_id": "p1"})
        return httpx.Response(404)

    c = ComfyClient("http://test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler_new), base_url="http://test"))
    assert await c.submit({"1": {"class_type": "SaveImage", "inputs": {}}}) == "p1"
    assert c._prefix == "/api"
    assert seen[0] == "/api/prompt"

    seen2 = []

    def handler_old(request: httpx.Request):
        seen2.append(request.url.path)
        if request.url.path == "/prompt" and request.method == "POST":
            return httpx.Response(200, json={"prompt_id": "p2"})
        return httpx.Response(404)

    c2 = ComfyClient("http://test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler_old), base_url="http://test"))
    assert await c2.submit({"1": {"class_type": "SaveImage", "inputs": {}}}) == "p2"
    assert c2._prefix == ""
    assert seen2[:2] == ["/api/prompt", "/prompt"]


# ============================================================
# 18) 后端接收路径的接口：越界路径一律 403
# ============================================================
def test_media_path_endpoints_reject_outside_paths(cfg, tmp_path):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"SECRET")
    with TestClient(app) as c:
        r = c.post("/api/v2/post/apply", json={"source": str(outside), "ops": [{"op": "trim", "duration": 1}]})
        assert r.status_code == 403
        inside = cfg.output_dir / "in" / "clip.mp4"
        inside.parent.mkdir(parents=True, exist_ok=True)
        inside.write_bytes(b"V")
        r2 = c.post("/api/v2/post/apply", json={"source": str(inside), "output": "/etc/evil.mp4", "ops": [{"op": "trim", "duration": 1}]})
        assert r2.status_code == 403
        r3 = c.post("/api/v2/post/queue", json={"source": str(inside), "output": "/etc/evil.mp4", "ops": [{"op": "trim", "duration": 1}]})
        assert r3.status_code == 403
        r4 = c.post("/api/v2/audio/mix", json={"video_path": str(inside), "voice_path": str(outside)})
        assert r4.status_code == 403
        b64 = "data:image/png;base64," + base64.b64encode(PNG).decode()
        r5 = c.post("/api/v2/mask/apply", json={"image_b64": b64, "ops": [{"op": "union", "with_image": str(outside)}]})
        assert r5.status_code == 403


# ============================================================
# 19) 诊断包与解读：既有测试保留，另验证 build_diagnostic_bundle 无死循环代码路径
# ============================================================
def test_diagnostic_bundle_clean_checks(cfg):
    bundle = doctor.build_diagnostic_bundle(cfg, [{"id": "python", "name": "Python", "status": "ok", "detail": "3.12", "suggestion": ""}])
    assert bundle["secrets_included"] is False and bundle["app_version"] == "4.1.0"
