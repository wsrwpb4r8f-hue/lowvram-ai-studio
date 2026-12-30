import base64
import json
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.agentdeck_bridge import BridgeState, parse_size, resolve_template, resolve_video_model, sanitize_data_url
from app.server import AppContext, create_app

PNG = b"\x89PNG\r\n\x1a\n" + b"BRIDGEIMG" * 4
MP4 = b"FAKEBRIDGEMP4" * 8


class FakeJob:
    def __init__(self, jid, kind, status="queued"):
        self.id = jid
        self.kind = kind
        self.status = status
        self.progress = 100.0 if status == "done" else 0.0
        self.stage = "完成" if status == "done" else "排队中"
        self.message = ""
        self.error = ""
        self.result = None
        self.created_at = time.time()
        self.finished_at = None
        self.params = {}


class FakeJobs:
    def __init__(self, output_dir: Path):
        self.jobs = {}
        self.image_reqs = []
        self.video_reqs = []
        self.cancelled = []
        self.output_dir = output_dir
        self.n = 0
        self.make_status = "done"

    def _next(self, kind):
        self.n += 1
        j = FakeJob(f"j{self.n}", kind)
        self.jobs[j.id] = j
        return j

    def submit_image(self, req):
        self.image_reqs.append(req)
        j = self._next("image")
        if self.make_status == "done":
            d = self.output_dir / "2026-12-30" / "image"
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"out_{j.id}.png"
            f.write_bytes(PNG)
            j.status = "done"
            j.result = {"items": [{"id": "x", "path": str(f), "filename": f.name}]}
        else:
            j.status = self.make_status
        return j

    def submit_video(self, req):
        self.video_reqs.append(req)
        j = self._next("video")
        j.status = "queued"
        return j

    def get_job(self, jid):
        return self.jobs.get(jid)

    def cancel_job(self, jid):
        j = self.jobs.get(jid)
        if j:
            j.status = "cancelled"
            self.cancelled.append(jid)
            return True
        return False


def finish_video(jobs: FakeJobs, jid: str, output_dir: Path, data: bytes = MP4) -> str:
    j = jobs.jobs[jid]
    d = output_dir / "2026-12-30" / "video"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"vid_{jid}.mp4"
    f.write_bytes(data)
    j.status = "done"
    j.result = {"items": [{"id": "v", "path": str(f), "filename": f.name}]}
    return str(f)


def build(cfg):
    ctx = AppContext(cfg)
    fake = FakeJobs(Path(cfg.output_dir))
    ctx.jobs = fake
    ctx.bridge.jobs = fake
    app = create_app(cfg, ctx)
    return ctx, fake, app


def enable_bridge(ctx, **kw):
    r = ctx.bridge.setup_card  # noqa
    ctx.config.set("bridge.enabled", True)
    ctx.config.set("bridge.rate_limit_per_min", kw.get("rate", 20))
    ctx.config.set("bridge.max_queue", kw.get("max_queue", 8))
    tok = ctx.bridge.ensure_token()
    return tok


def auth(tok):
    return {"Authorization": f"Bearer {tok}"}


# ---------------- 纯函数 ----------------
def test_pure_helpers():
    assert parse_size("1024x1024") == (1024, 1024)
    assert parse_size("800*600") == (800, 600)
    assert parse_size("5000x10") == (2048, 64)
    assert parse_size("bad") == (1024, 1024)
    assert parse_size(None) == (1024, 1024)
    tids = ["realistic", "anime", "guofeng", "ecommerce", "cinematic"]
    assert resolve_template("anime", tids) == "anime"
    assert resolve_template("sdxl-base", tids) == "anime"
    assert resolve_template("flux2-klein-4b", tids) == "realistic"
    assert resolve_template("whatever", tids) == "realistic"
    assert resolve_template("", tids) == "realistic"
    assert resolve_video_model("minimax_h3_ref2va", "x") == "minimax_h3_ref2va"
    assert resolve_video_model("ref2va-whatever", "x") == "minimax_h3_ref2va_pruned"
    assert resolve_video_model("", "minimax_h3_fl2va_pruned") == "minimax_h3_fl2va_pruned"
    assert resolve_video_model("unknown-model", "minimax_h3_fl2va_pruned") == "minimax_h3_fl2va_pruned"
    with pytest.raises(Exception):
        sanitize_data_url("http://example.com/a.png")
    with pytest.raises(Exception):
        sanitize_data_url("data:image/png;base64," + base64.b64encode(b"x" * (17 * 1024 * 1024)).decode())


# ---------------- 默认关闭 / 鉴权 ----------------
def test_disabled_by_default_and_loopback_guard(cfg):
    ctx, fake, app = build(cfg)
    assert ctx.bridge.enabled is False
    assert ctx.config.get("bridge.token", "") == ""
    client = TestClient(app)
    r = client.get("/api/v2/bridge/health")
    assert r.status_code == 503 and "未开启" in r.json()["detail"]
    r = client.post("/api/v2/bridge/v1/images/generations", json={"prompt": "x", "model": "realistic"})
    assert r.status_code == 503
    # 管理端仍可读（本机回环）且显示关闭
    c = client.get("/api/v2/bridge/config").json()
    assert c["enabled"] is False and c["loopback_only"] is True and c["token_set"] is False


def test_enable_token_strength_masking_and_rotation(cfg):
    ctx, fake, app = build(cfg)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/config", json={"enabled": True, "rate_limit_per_min": 5, "max_queue": 3})
    assert r.status_code == 200
    c = r.json()
    assert c["enabled"] is True and c["token_set"] is True and c["rate_limit_per_min"] == 5 and c["max_queue"] == 3
    tok = ctx.bridge.token()
    assert len(tok) >= 40 and c["token_masked"] != tok and "***" in c["token_masked"]
    # /api/config 打码、不含明文
    pub = client.get("/api/config").json()
    assert pub["bridge"]["token"] != tok and pub["bridge"]["token_set"] is True
    assert tok not in json.dumps(pub)
    # 掩码值回传不会覆盖真 token
    client.post("/api/config", json={"patch": {"bridge": {"token": c["token_masked"]}}})
    assert ctx.bridge.token() == tok
    # 文件权限 600
    assert oct(ctx.config.path.stat().st_mode & 0o777) == "0o600"
    # 密码学强度：连续两次轮换不同、足够长
    t1 = client.post("/api/v2/bridge/token", json={"rotate": True}).json()["token"]
    t2 = client.post("/api/v2/bridge/token", json={"rotate": True}).json()["token"]
    assert t1 != t2 and t1 != tok and len(t1) >= 40
    assert ctx.bridge.token() == t2 and t2 not in json.dumps(client.get("/api/config").json())
    # 配置里 update 传空 token 不会清掉
    client.post("/api/config", json={"patch": {"bridge": {"token": ""}}})
    assert ctx.bridge.token() == t2


def test_auth_required_wrong_token_and_rate_limit(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx, rate=3)
    client = TestClient(app)
    assert client.get("/api/v2/bridge/health").status_code == 401
    assert client.get("/api/v2/bridge/health", headers=auth("wrong")).status_code == 401
    # 错误 token 不计入限流；正确 token 3 次内通过，第 4 次 429 + Retry-After
    for i in range(3):
        r = client.get("/api/v2/bridge/health", headers=auth(tok))
        assert r.status_code == 200, r.text
    r = client.get("/api/v2/bridge/health", headers=auth(tok))
    assert r.status_code == 429 and int(r.headers.get("Retry-After", "0")) >= 1


def test_rate_limit_window_resets_with_clock(cfg):
    ctx, fake, app = build(cfg)
    now = [1000.0]
    ctx.bridge.clock = lambda: now[0]
    tok = enable_bridge(ctx, rate=2)
    assert ctx.bridge.verify_token(tok)
    ctx.bridge.check_rate("k")
    ctx.bridge.check_rate("k")
    with pytest.raises(Exception):
        ctx.bridge.check_rate("k")
    now[0] += 61.0
    ctx.bridge.check_rate("k")  # 窗口滑动后可再次请求


async def test_non_loopback_rejected_even_with_valid_token(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    transport = httpx.ASGITransport(app=app, client=("10.0.0.8", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        r = await ac.get("/api/v2/bridge/health", headers=auth(tok))
        assert r.status_code == 403
        r = await ac.post("/api/v2/bridge/v1/images/generations", json={"prompt": "x"}, headers=auth(tok))
        assert r.status_code == 403
        r = await ac.get("/api/v2/bridge/config")
        assert r.status_code == 403  # 管理端也只认回环
        r = await ac.post("/api/v2/bridge/token", json={})
        assert r.status_code == 403
    assert len(fake.image_reqs) == 0


def test_health_capabilities_and_lan_auth_exempt(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    h = client.get("/api/v2/bridge/health", headers=auth(tok)).json()
    assert h["ok"] is True and h["version"] == __version__ and h["loopback_only"] is True and h["queue"]["max"] == 8
    cap = client.get("/api/v2/bridge/capabilities", headers=auth(tok)).json()
    assert cap["images"]["openai_endpoint"].endswith("/v1/images/generations")
    assert cap["videos"]["taskIdPath"] == "task_id" and cap["videos"]["videoUrlPath"] == "data[0].url"
    assert "minimax_h3_fl2va_pruned" in cap["videos"]["models"]
    assert "SSRF" in cap["image_input_rule"]
    assert [t["id"] for t in cap["images"]["templates"]][:2] == ["realistic", "anime"]


# ---------------- 生图 ----------------
def test_openai_images_generations_sync(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/v1/images/generations", headers=auth(tok), json={"model": "anime", "prompt": "1girl, hanfu", "n": 2, "size": "832x1216"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["data"]) == 2
    for item in data["data"]:
        assert base64.b64decode(item["b64_json"]) == PNG
        u = urlparse(item["url"])
        assert u.path.startswith("/api/v2/bridge/files/")
        assert "sig=" in u.query and "exp=" in u.query
    assert len(fake.image_reqs) == 2
    req0 = fake.image_reqs[0]
    assert req0["template_id"] == "anime" and req0["prompt"] == "1girl, hanfu" and req0["width"] == 832 and req0["height"] == 1216
    assert fake.image_reqs[1]["seed"] == fake.image_reqs[0]["seed"] + 1 if "seed" in req0 else True
    # 签名 URL 不带 Bearer 也能取到文件
    u = urlparse(data["data"][0]["url"])
    fr = client.get(u.path + "?" + u.query)
    assert fr.status_code == 200 and fr.content == PNG


def test_images_async_endpoint_and_validation(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/images", headers=auth(tok), json={"prompt": "a cat", "size": "800x600", "model": "flux2-klein", "wait": False})
    assert r.status_code == 202
    j = r.json()
    assert j["task_id"] and j["status"] == "done" and j["data"] and j["data"][0]["url"]
    assert fake.image_reqs[0]["width"] == 800 and fake.image_reqs[0]["template_id"] == "realistic"
    assert client.post("/api/v2/bridge/images", headers=auth(tok), json={}).status_code == 400
    assert client.post("/api/v2/bridge/images", headers=auth(tok), json={"prompt": "x" * 5000}).status_code == 413
    assert client.post("/api/v2/bridge/images", headers=auth(tok), json={"prompt": "x", "seed": "abc"}).status_code == 400
    r = client.post("/api/v2/bridge/images", headers=auth(tok), json={"prompt": "x", "wait": True})
    assert r.status_code == 200 and r.json()["status"] == "done"


def test_openai_images_failure_returns_502_error_shape(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    fake.make_status = "failed"
    client = TestClient(app)
    r = client.post("/api/v2/bridge/v1/images/generations", headers=auth(tok), json={"prompt": "x", "model": "realistic"})
    assert r.status_code == 502
    body = r.json()
    assert body["error"]["type"] == "generation_failed"
    # prompt 为空 → OpenAI 风格 400
    r2 = client.post("/api/v2/bridge/v1/images/generations", headers=auth(tok), json={"prompt": ""})
    assert r2.status_code == 400 and r2.json()["error"]["type"] == "invalid_request_error"


# ---------------- 生视频 + AgentDeck 轮询流程 ----------------
def test_videos_agentdeck_custom_rest_flow(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "a cat stretches, slow push-in", "model": "minimax_h3_fl2va_pruned", "resolution": "832x480", "frames": 124, "seed": 7})
    assert r.status_code == 202
    j = r.json()
    assert j["status"] == "queued" and j["task_id"] and j["data"] == []
    tid = j["task_id"]
    assert fake.video_reqs[0]["mode"] == "t2v" and fake.video_reqs[0]["seed"] == 7 and fake.video_reqs[0]["frames"] == 124
    # 还在跑 → status running，无 url
    fake.jobs[tid].status = "running"
    s = client.get(f"/api/v2/bridge/videos/{tid}", headers=auth(tok)).json()
    assert s["status"] == "running" and s["data"] == []
    # 完成 → done + data[0].url
    finish_video(fake, tid, Path(cfg.output_dir))
    s = client.get(f"/api/v2/bridge/videos/{tid}", headers=auth(tok)).json()
    assert s["status"] == "done" and len(s["data"]) == 1 and s["data"][0]["url"].startswith("http://testserver/api/v2/bridge/files/")
    url = urlparse(s["data"][0]["url"])
    fr = client.get(url.path + "?" + url.query)
    assert fr.status_code == 200 and fr.content == MP4
    # 通用 jobs 端点
    g = client.get(f"/api/v2/bridge/jobs/{tid}", headers=auth(tok)).json()
    assert g["task_id"] == tid and g["items"][0]["filename"].endswith(".mp4")
    # 失败映射为 error
    fake.jobs[tid].status = "failed"
    fake.jobs[tid].error = "CUDA out of memory"
    s2 = client.get(f"/api/v2/bridge/videos/{tid}", headers=auth(tok)).json()
    assert s2["status"] == "error" and "out of memory" in s2["error"]
    # 未知任务 / 非桥接任务 404
    assert client.get("/api/v2/bridge/videos/nope", headers=auth(tok)).status_code == 404
    fake.jobs["internal"] = FakeJob("internal", "image", "done")
    assert client.get("/api/v2/bridge/jobs/internal", headers=auth(tok)).status_code == 404


def test_videos_i2v_data_url_only_and_limits(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    data_url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x", "image": data_url, "reference_images": [data_url], "model": "ref2va"})
    assert r.status_code == 202
    req = fake.video_reqs[0]
    assert req["mode"] == "i2v" and req["image_b64"] == data_url and req["ref_images_b64"] == [data_url]
    assert req["model_type"] == "minimax_h3_ref2va_pruned"
    # http URL 被拒（防 SSRF）
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x", "image": "http://169.254.169.254/latest"})
    assert r.status_code == 400
    # 参数范围
    assert client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x", "frames": 9999}).status_code == 400
    assert client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x", "resolution": "64x64"}).status_code == 400
    assert client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x", "resolution": "bad"}).status_code == 400
    assert client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": ""}).status_code == 400
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "ok", "steps": 999})
    assert r.status_code == 202 and fake.video_reqs[-1]["steps"] == 50


def test_signed_file_url_security(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "x"})
    tid = r.json()["task_id"]
    finish_video(fake, tid, Path(cfg.output_dir))
    s = client.get(f"/api/v2/bridge/videos/{tid}", headers=auth(tok)).json()
    u = urlparse(s["data"][0]["url"])
    q = parse_qs(u.query)
    # 篡改签名 / 篡改过期时间 → 403
    bad = dict(sig=["0" * 64], exp=q["exp"])
    assert client.get(u.path, params={"exp": q["exp"][0], "sig": bad["sig"][0]}).status_code == 403
    assert client.get(u.path, params={"exp": str(int(q["exp"][0]) + 1), "sig": q["sig"][0]}).status_code == 403
    # 过期签名 → 403
    exp_old = int(ctx.bridge.clock()) - 10
    sig_old = ctx.bridge._sign(tid, f"vid_{tid}.mp4", exp_old)
    assert client.get(u.path, params={"exp": exp_old, "sig": sig_old}).status_code == 403
    # 不属于该任务的文件名 → 404（即便签名有效）
    sig_other = ctx.bridge._sign(tid, "other.mp4", int(ctx.bridge.clock()) + 100)
    assert client.get(f"/api/v2/bridge/files/{tid}/other.mp4", params={"exp": int(ctx.bridge.clock()) + 100, "sig": sig_other}).status_code == 404
    # 路径穿越文件名 → 404
    assert client.get(f"/api/v2/bridge/files/{tid}/..%2F..%2Fconfig.local.json", params={"exp": q["exp"][0], "sig": q["sig"][0]}).status_code == 404
    # 关闭桥接后签名 URL 也失效
    ctx.config.set("bridge.enabled", False)
    assert client.get(u.path, params={"exp": q["exp"][0], "sig": q["sig"][0]}).status_code == 503


def test_queue_full_and_cancel(cfg):
    ctx, fake, app = build(cfg)
    tok = enable_bridge(ctx, max_queue=1)
    client = TestClient(app)
    r = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "first"})
    assert r.status_code == 202
    tid = r.json()["task_id"]
    # 队列已满（1 个在跑）
    r2 = client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "second"})
    assert r2.status_code == 429 and "队列已满" in r2.json()["detail"]
    r3 = client.post("/api/v2/bridge/v1/images/generations", headers=auth(tok), json={"prompt": "x", "model": "realistic"})
    assert r3.status_code == 429 and r3.json()["error"]["code"] == "queue_full"
    # 取消后队列释放
    assert client.post(f"/api/v2/bridge/jobs/{tid}/cancel", headers=auth(tok)).json()["ok"] is True
    assert fake.cancelled == [tid]
    assert client.post("/api/v2/bridge/videos", headers=auth(tok), json={"prompt": "third"}).status_code == 202


# ---------------- 接入说明卡 / 脱敏 ----------------
def test_setup_card_and_token_not_leaked(cfg):
    ctx, fake, app = build(cfg)
    client = TestClient(app)
    tok = enable_bridge(ctx)
    # 不带 token 的卡只出现占位符
    c = client.get("/api/v2/bridge/setup-card").json()
    assert c["image_channel"]["Base URL"] == "http://testserver/api/v2/bridge" or c["image_channel"]["Base URL"].startswith("http://")
    assert c["image_channel"]["完整地址"].endswith("/api/v2/bridge/v1/images/generations")
    assert c["video_channel"]["Submit Path"] == "/api/v2/bridge/videos"
    assert c["video_channel"]["Status Path"] == "/api/v2/bridge/videos/{taskId}"
    assert c["video_channel"]["taskIdPath"] == "task_id" and c["video_channel"]["videoUrlPath"] == "data[0].url"
    assert tok not in json.dumps(c, ensure_ascii=False)
    assert "Bridge Token" in c["markdown"]
    # with_token=true 才把明文放进卡片（只给本机管理端复制用）
    c2 = client.get("/api/v2/bridge/setup-card", params={"with_token": "true"}).json()
    assert tok in c2["markdown"] and c2["image_channel"]["API Key"] == tok
    # 诊断包绝不含 Bridge Token
    ctx.config.set("network.hf_token", "test-hf-token-fixture-xyz")
    diag = client.get("/api/doctor/diagnostics")
    assert diag.status_code == 200
    text = diag.text
    assert tok not in text and "test-hf-token-fixture-xyz" not in text
    assert '"bridge_token_included": false' in text or '"bridge_token_included":false' in text
    # 诊断包的 app_version 是 2.0.0
    assert diag.json()["app_version"] == __version__
