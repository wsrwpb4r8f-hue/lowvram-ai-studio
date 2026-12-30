from types import SimpleNamespace

from app.vram import GpuMonitor, parse_nvidia_smi, parse_pynvml


def test_parse_nvidia_smi():
    out = "0, NVIDIA GeForce RTX 5070 Laptop GPU, 8188, 1024, 7164\n"
    gpus = parse_nvidia_smi(out)
    assert len(gpus) == 1
    assert gpus[0]["name"].startswith("NVIDIA GeForce RTX 5070")
    assert gpus[0]["total_mb"] == 8188
    assert gpus[0]["free_mb"] == 7164


def test_parse_pynvml():
    out = parse_pynvml([{"index": 0, "name": "X", "total": 8 * 1024**3, "used": 1024**3, "free": 7 * 1024**3}])
    assert out[0]["total_mb"] == 8192
    assert out[0]["used_mb"] == 1024


def test_monitor_with_fake_runner():
    def runner(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="0, RTX 5070, 8188, 2000, 6188\n", stderr="")

    m = GpuMonitor(runner=runner)
    q = m.query()
    assert q["available"] is True
    assert q["backend"] == "nvidia-smi"
    assert q["free_mb"] == 6188
    assert m.free_mb() == 6188


def test_monitor_graceful_no_gpu():
    def runner(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    m = GpuMonitor(runner=runner)
    q = m.query()
    assert q["available"] is False
    assert q["free_mb"] is None
    assert "没有检测到" in q["note"]
    assert m.free_mb() is None
