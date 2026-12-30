import asyncio
import json
import sys
import textwrap
from pathlib import Path

import pytest

from app.wangp_client import (
    WangPClient,
    WanGPResult,
    build_cli_args,
    build_command,
    build_settings,
    clean_settings,
    parse_progress_line,
)


def test_build_settings_t2v_and_i2v(tmp_path):
    s = build_settings("a cat", model_type="minimax_h3_fl2va_pruned", resolution="832x480", frames=124, steps=8, fps=24, seed=42)
    assert s["model_type"] == "minimax_h3_fl2va_pruned"
    assert s["video_length"] == 124 and s["force_fps"] == "24"
    assert s["resolution"] == "832x480"
    assert "image_start" not in s
    img = tmp_path / "first.png"
    img.write_bytes(b"x")
    s2 = build_settings("a cat", image_path=str(img))
    assert s2["image_prompt_type"] == "S" and s2["image_start"].endswith("first.png")
    assert "seed" not in clean_settings({"prompt": "x", "_low_vram": True})


def test_low_vram_cli_args():
    assert build_cli_args({}, low_vram_level=0) == []
    a1 = build_cli_args({}, low_vram_level=1)
    assert "--profile" in a1 and "4.5" in a1 and "--quantize-transformer" in a1 and "sdpa" in a1
    a2 = build_cli_args({}, low_vram_level=2)
    assert "5" in a2 and "--perc-reserved-mem-max" in a2 and "0.4" in a2 and "--max-vram" in a2 and "--max-ram" in a2
    # settings 里的 _low_vram 标记 → 自动 1 档
    a3 = build_cli_args({"_low_vram": True})
    assert "4.5" in a3


def test_build_command_no_raw_prompt():
    cmd = build_command("python", "wgp.py", "s.json", "out", ["--profile", "4"], verbose=2)
    assert cmd[:5] == ["python", "wgp.py", "--process", "s.json", "--output-dir"]
    assert "out" in cmd and "--verbose" in cmd
    assert "--prompt" not in cmd
    assert "--dry-run" in build_command("python", "wgp.py", "s.json", "out", dry_run=True)


def test_parse_progress_lines():
    p = parse_progress_line("[12/30] Prompt 1/3 - Denoising | Phase 2/2 Low Noise")
    assert p["current"] == 12 and p["total"] == 30 and p["percent"] == 40.0
    assert "Denoising" in p["phase"]
    q = parse_progress_line("Queue completed: 1/1 tasks in 5m 23s")
    assert q["type"] == "queue_done" and q["done"] == 1
    assert parse_progress_line("Video saved")["type"] == "saved"
    assert parse_progress_line("Task 1 completed")["type"] == "task_done"
    assert parse_progress_line("hello world") is None


FAKE_WGP = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path
    args = sys.argv[1:]
    if "--dry-run" in args:
        print("dry run ok")
        sys.exit(0)
    if "--dump-settings" in args:
        print(json.dumps(args, ensure_ascii=False))
    settings_path = args[args.index("--process") + 1]
    out_dir = Path(args[args.index("--output-dir") + 1])
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    gen = (out_dir / "test_gen.py").read_text(encoding="utf-8") if (out_dir / "test_gen.py").exists() else ""
    mode = Path(__file__).with_name("fake_mode.txt").read_text() if Path(__file__).with_name("fake_mode.txt").exists() else "ok"
    print("[1/4] Prompt 1/1 - Denoising | Phase 1/2", flush=True)
    if mode == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", flush=True)
        sys.exit(1)
    if mode == "hang":
        time.sleep(30)
    print("[4/4] Prompt 1/1 - VAE Decoding", flush=True)
    if "low" in gen:
        pass
    (out_dir / "video_0001.mp4").write_bytes(b"FAKEVIDEO")
    print("Video saved", flush=True)
    print("Queue completed: 1/1 tasks in 0m 2s", flush=True)
    sys.exit(0)
    """
)


def setup_fake_wangp(tmp_path, mode="ok"):
    d = tmp_path / "WanGP"
    d.mkdir(exist_ok=True)
    (d / "wgp.py").write_text(FAKE_WGP, encoding="utf-8")
    (d / "fake_mode.txt").write_text(mode)
    return d


async def test_run_cli_success_real_subprocess(cfg, tmp_path):
    wangp_dir = setup_fake_wangp(tmp_path)
    cfg.set("wangp.path", str(wangp_dir))
    cfg.set("wangp.python", sys.executable)
    out_dir = tmp_path / "out"
    client = WangPClient(str(wangp_dir), sys.executable, "wgp.py", env=cfg.subprocess_env())
    assert client.available()
    events = []
    res = await client.run(
        build_settings("neon train", frames=124),
        out_dir,
        work_temp_dir=tmp_path / "temp",
        on_progress=lambda e: events.append(e),
        timeout=30,
    )
    assert res.success is True, res.error
    assert res.returncode == 0
    assert any(f.endswith(".mp4") for f in res.output_files)
    assert any(e["type"] == "progress" for e in events)
    assert any(e["type"] == "queue_done" for e in events)
    # settings 临时文件被写到 temp 目录，内容正确
    files = list((tmp_path / "temp").glob("wangp_settings_*.json"))
    assert files and json.loads(files[0].read_text(encoding="utf-8"))["prompt"] == "neon train"


async def test_run_cli_oom_detected(cfg, tmp_path):
    wangp_dir = setup_fake_wangp(tmp_path, mode="oom")
    client = WangPClient(str(wangp_dir), sys.executable, env=cfg.subprocess_env())
    res = await client.run(build_settings("x"), tmp_path / "out2", work_temp_dir=tmp_path / "t", timeout=30)
    assert res.success is False
    assert res.oom is True
    assert res.returncode == 1


async def test_run_cli_dry_run(cfg, tmp_path):
    wangp_dir = setup_fake_wangp(tmp_path)
    client = WangPClient(str(wangp_dir), sys.executable, env=cfg.subprocess_env())
    res = await client.run(build_settings("x"), tmp_path / "out3", work_temp_dir=tmp_path / "t", dry_run=True, timeout=30)
    assert res.success and res.dry_run


async def test_run_cli_cancel(cfg, tmp_path):
    wangp_dir = setup_fake_wangp(tmp_path, mode="hang")
    client = WangPClient(str(wangp_dir), sys.executable, env=cfg.subprocess_env())
    cancel = asyncio.Event()

    async def trigger():
        await asyncio.sleep(1.0)
        cancel.set()

    asyncio.create_task(trigger())
    res = await client.run(build_settings("x"), tmp_path / "out4", work_temp_dir=tmp_path / "t", cancel_event=cancel, timeout=20)
    assert res.cancelled is True
    assert res.success is False


async def test_unavailable_client(tmp_path):
    client = WangPClient("", sys.executable)
    assert not client.available()
    res = await client.run({}, tmp_path)
    assert res.success is False and "未就绪" in res.error
