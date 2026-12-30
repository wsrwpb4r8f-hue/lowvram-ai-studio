"""v4.0.0 提示词通配符 & 动态组合引擎测试（单元 + API + 生图/视频/矩阵/成片打通）。"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app import storyboard, wildcards
from app.config import Config
from app.gallery import GalleryStore
from app.gpu_mutex import GpuMutex
from app.grid_matrix import GridMatrixRunner, GridStore
from app.jobs import JobManager
from app.preferences import PreferenceStore
from app.server import AppContext, create_app
from app.wangp_client import WanGPResult
from app.wildcards import WildcardError, WildcardStore

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


# ---------------- 引擎单元 ----------------
def test_basic_choice_random_reproducible_with_seed():
    text = "{清晨|黄昏|深夜} 的 {海边|街头}"
    a = wildcards.expand(text, mode="random", seed=42)
    b = wildcards.expand(text, mode="random", seed=42)
    assert a["results"] == b["results"]
    assert a["seed"] == 42 and a["count"] == 1
    r = a["results"][0]
    assert any(r.startswith(x) for x in ("清晨", "黄昏", "深夜"))
    assert any(x in r for x in ("海边", "街头"))
    # 不带种子也会回填一个具体种子 → 可复现
    c = wildcards.expand(text, mode="random")
    again = wildcards.expand(text, mode="random", seed=c["seed"])
    assert again["results"] == c["results"]


def test_many_seeds_visit_multiple_options():
    seen = {wildcards.expand("{a|b|c|d}", mode="random", seed=s)["results"][0] for s in range(30)}
    assert len(seen) >= 3


def test_sequential_cycles_by_index():
    assert [wildcards.expand("{红|绿|蓝}", mode="sequential", index=i)["results"][0] for i in range(5)] == ["红", "绿", "蓝", "红", "绿"]


def test_nested_braces():
    res = wildcards.expand("{清晨|{晴天|雨天}}", mode="cartesian")
    assert res["results"] == ["清晨", "晴天", "雨天"]


def test_cartesian_full_combinations_and_limit():
    res = wildcards.expand("{a|b} {1|2|3}", mode="cartesian")
    assert res["results"] == ["a 1", "a 2", "a 3", "b 1", "b 2", "b 3"]
    with pytest.raises(WildcardError) as exc:
        wildcards.expand("{a|b|c|d|e} {1|2|3|4} {x|y|z|w}", mode="cartesian", max_results=20)
    assert "超过上限" in str(exc.value)


def test_variables_and_libs_and_unresolved():
    out = wildcards.expand(
        "{角色} 站在 {光影} 里，{风格}，{未知标记}，{a|b}",
        mode="cartesian",
        variables={"角色": "小兰", "风格": "国风"},
        libs={"光影": ["清晨逆光", "夜晚霓虹"]},
    )
    assert out["results"] == ["小兰 站在 清晨逆光 里，国风，{未知标记}，a", "小兰 站在 清晨逆光 里，国风，{未知标记}，b", "小兰 站在 夜晚霓虹 里，国风，{未知标记}，a", "小兰 站在 夜晚霓虹 里，国风，{未知标记}，b"]
    assert out["unresolved"] == ["{未知标记}"]


def test_empty_option_and_unmatched_braces_kept_literal():
    assert wildcards.expand("猫{a|}", mode="cartesian")["results"] == ["猫a", "猫"]
    assert wildcards.expand("未闭合 {a|b", mode="random", seed=1)["results"] == ["未闭合 {a|b"]
    assert wildcards.expand("{a|b}", mode="random", seed=1)["ok"] is True


def test_self_referencing_variable_raises_not_hangs():
    with pytest.raises(WildcardError) as exc:
        wildcards.expand("{循环}", mode="random", seed=1, variables={"循环": "{循环}"}, max_results=10)
    assert "层数过深" in str(exc.value)


def test_bad_mode_and_bad_seed_raise():
    with pytest.raises(WildcardError):
        wildcards.expand("x", mode="nope")
    with pytest.raises(WildcardError):
        wildcards.expand("{a|b}", mode="random", seed="abc")


def test_expand_for_prompt_off_returns_none():
    assert wildcards.expand_for_prompt("x", None) is None
    assert wildcards.expand_for_prompt("x", {"mode": "off"}) is None
    r = wildcards.expand_for_prompt("{a|b}", {"mode": "random", "seed": 5})
    assert r and r["results"][0] in ("a", "b") and r["source"] == "{a|b}"


# ---------------- 词库存储 ----------------
def test_wildcard_store_crud_and_safe_names(tmp_path):
    store = WildcardStore(tmp_path)
    info = store.save_lib("光影", "# 注释\n清晨逆光\n\n夜晚霓虹\n清晨逆光\n")
    assert info["name"] == "光影" and info["count"] == 2
    assert store.read_lib("光影") == ["清晨逆光", "夜晚霓虹"]
    assert [x["name"] for x in store.list_libs()] == ["光影"]
    assert "光影" in store.libs_dict()
    # 危险名字被清洗，不会写出目录
    safe = store.save_lib("../../evil", "a\nb")
    assert safe["name"] == "evil"
    assert (tmp_path / "wildcards" / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()
    with pytest.raises(WildcardError):
        store.save_lib("...", "x")
    assert store.delete_lib("光影") is True
    assert store.delete_lib("光影") is False


# ---------------- API ----------------
def test_wildcards_api_flow(cfg):
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        r = c.post("/api/v2/wildcards", json={"name": "景别", "content": "特写\n近景\n远景"})
        assert r.status_code == 200 and r.json()["item"]["count"] == 3
        lst = c.get("/api/v2/wildcards").json()
        assert any(x["name"] == "景别" for x in lst["items"]) and lst["dir"].endswith("wildcards")
        assert c.get("/api/v2/wildcards/景别").json()["lines"] == ["特写", "近景", "远景"]
        pv = c.post("/api/v2/wildcards/preview", json={"text": "{景别} 的 {角色}，{风格}，{a|b}", "mode": "cartesian", "seed": 3}).json()
        assert pv["ok"] and pv["count"] == 6
        assert any(x.startswith("特写 的 主角，cinematic，") for x in pv["results"])
        assert "角色" in pv["variables"]
        # 顺序模式
        seq = c.post("/api/v2/wildcards/preview", json={"text": "{景别}", "mode": "sequential", "index": 1}).json()
        assert seq["results"] == ["近景"]
        # 错误处理
        assert c.post("/api/v2/wildcards/preview", json={"text": "", "mode": "random"}).status_code == 400
        assert c.post("/api/v2/wildcards/preview", json={"text": "{a|b}", "mode": "bad"}).status_code == 400
        assert c.post("/api/v2/wildcards", json={"name": "..", "content": "x"}).status_code in (200, 400)
        assert c.delete("/api/v2/wildcards/景别").status_code == 200
        assert c.delete("/api/v2/wildcards/景别").status_code == 404
        assert c.get("/api/v2/wildcards/不存在").status_code == 404


# ---------------- 打通：生图 / 生视频 / 参数矩阵 / 成片 ----------------
class _FakeClient:
    def __init__(self, facade):
        self.facade = facade
        self.workflows = []

    async def submit(self, wf):
        self.workflows.append(json.dumps(wf, ensure_ascii=False))
        return "p1"

    async def wait(self, pid, **kw):
        return {"outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        return f"{subfolder}/{filename}"

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class _FakeComfy:
    def __init__(self):
        self.client = _FakeClient(self)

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
        return {
            "UNETLoader": ["flux-2-klein-4b-fp8.safetensors"],
            "CLIPLoader": ["qwen_3_4b.safetensors"],
            "VAELoader": ["flux2-vae.safetensors"],
            "CheckpointLoaderSimple": ["sd_xl_base_1.0.safetensors"],
        }.get(node_cls, [])


class _Gpu:
    def query(self):
        return {"available": False, "gpus": [], "free_mb": None, "used_mb": None}

    def free_mb(self):
        return None


async def _wait(job, timeout=5.0):
    import asyncio

    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.01)
    return job


async def test_image_job_expands_wildcard_prompt(cfg):
    cfg.set("wildcards.dir", "")
    store = WildcardStore(cfg.data_dir)
    store.save_lib("景别", ["特写", "远景"])
    comfy = _FakeComfy()
    jm = JobManager(cfg, comfy, type("W", (), {"available": lambda self: False})(), GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _Gpu())
    job = jm.submit_image({"template_id": "realistic", "prompt": "{景别} 一只橘猫", "seed": 11, "translate": False, "wildcards": {"mode": "sequential", "index": 1, "seed": 5}})
    await _wait(job)
    assert job.status == "done", job.error
    wc = job.params.get("wildcard")
    assert wc and wc["results"] == ["远景 一只橘猫"] and wc["mode"] == "sequential"
    assert "远景" in comfy.client.workflows[0]
    # 记录里也带了 wildcard 信息（可复现）
    assert job.params["prompt"].startswith("远景")


async def test_video_job_expands_wildcard_prompt(cfg):
    captured = {}

    class _WangP:
        def available(self):
            return True

        def client(self):
            return self

        async def run(self, settings, out_dir, **kw):
            captured["settings"] = settings
            return WanGPResult(False, 1, error="stop-here")

    jm = JobManager(cfg, _FakeComfy(), _WangP(), GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _Gpu())
    job = jm.submit_video({"prompt": "{a|b|c} 海浪", "mode": "t2v", "seed": 7, "wildcards": {"mode": "sequential", "index": 2, "seed": 7}})
    await _wait(job)
    assert job.status == "failed"
    assert captured["settings"]["prompt"] == "c 海浪"
    assert job.params["wildcard"]["results"] == ["c 海浪"]


def test_grid_request_carries_wildcard_settings(tmp_path):
    store = GridStore(tmp_path)
    runner = GridMatrixRunner(store, image_fn=lambda r: {"ok": True})
    run = runner.create({"steps": [8, 12]}, prompt="{a|b} cat", wildcard={"mode": "random", "seed": 9})
    assert run["wildcard"] == {"mode": "random", "seed": 9, "variables": {}}
    for cell in run["cells"]:
        req = runner._request_for(run, cell)
        assert req["wildcards"] == {"mode": "random", "seed": 9, "variables": {}}
    run2 = runner.create({"steps": [8]}, prompt="no wc", wildcard={"mode": "off"})
    assert "wildcards" not in runner._request_for(run2, run2["cells"][0])


async def test_storyboard_runner_expands_scene_wildcard(tmp_path, cfg):
    store = storyboard.StoryboardStore(cfg.data_dir)
    calls = []

    async def image_fn(req):
        calls.append(req)
        p = tmp_path / f"img{len(calls)}.png"
        p.write_bytes(PNG)
        return {"ok": True, "path": str(p)}

    async def video_fn(req):
        p = tmp_path / f"vid{len(calls)}.mp4"
        p.write_bytes(b"V")
        return {"ok": True, "path": str(p), "duration_s": 5.0}

    runner = storyboard.StoryboardRunner(store, cfg, image_fn=image_fn, video_fn=video_fn)
    proj = storyboard.new_project(title="通配符成片", script="一只猫在{窗台|屋顶}上晒太阳", max_shots=1)
    proj["wildcard_mode"] = "sequential"
    proj["wildcards"] = {"窗台": ["窗台", "屋顶"]}
    proj["character"]["name"] = "小橘"
    proj["wildcard_vars"] = {"天气": ["晴天", "雨天"]}
    store.save(proj)
    res = await runner.run(proj["id"])
    assert res["ok"] is True, res
    saved = store.load(proj["id"])
    sc = saved["scenes"][0]
    assert sc.get("wildcard_expanded") == "一只猫在窗台上晒太阳"
    assert "一只猫在窗台上晒太阳" in calls[0]["prompt"]
    assert any("通配符展开" in lg["msg"] for lg in saved.get("logs", []))
    # 变量 {角色} / {天气} 在成片里自动可用（项目变量 + 角色卡名）
    proj2 = storyboard.new_project(title="变量", script="一只猫叫{角色}，天气{天气}", max_shots=1)
    proj2["character"]["name"] = "小橘"
    proj2["wildcard_mode"] = "random"
    proj2["wildcard_vars"] = {"天气": "晴天"}
    store.save(proj2)
    calls.clear()
    res2 = await runner.run(proj2["id"])
    assert res2["ok"] is True, res2
    assert store.load(proj2["id"])["scenes"][0]["wildcard_expanded"] == "一只猫叫小橘，天气晴天"
    assert "一只猫叫小橘" in calls[0]["prompt"]


async def test_storyboard_wildcard_error_reports_chinese(tmp_path, cfg):
    store = storyboard.StoryboardStore(cfg.data_dir)

    async def image_fn(req):
        p = tmp_path / "x.png"
        p.write_bytes(PNG)
        return {"ok": True, "path": str(p)}

    async def video_fn(req):
        p = tmp_path / "x.mp4"
        p.write_bytes(b"V")
        return {"ok": True, "path": str(p)}

    runner = storyboard.StoryboardRunner(store, cfg, image_fn=image_fn, video_fn=video_fn)
    proj = storyboard.new_project(title="超出上限", script="一发入魂", max_shots=1)
    proj["scenes"][0]["prompt"] = "{a|b|c|d|e} {1|2|3|4} {x|y|z|w} {甲|乙|丙}"
    proj["wildcard_mode"] = "cartesian"
    store.save(proj)
    res = await runner.run(proj["id"])
    assert res["ok"] is False and res["status"] == "paused"
    saved = store.load(proj["id"])
    assert "通配符展开失败" in saved["scenes"][0]["error"]
