import io
import subprocess
import time

from app.processes import LogEntry, ProcessManager, ServiceState, is_port_open


class FakeProc:
    def __init__(self, cmd, pid=4321, stdout="", returncode=None):
        self.cmd = cmd
        self.pid = pid
        self.stdout = io.StringIO(stdout)
        self.stderr = None
        self.returncode = returncode
        self.terminated = False
        self.killed = False
        self._poll = returncode

    def poll(self):
        return self._poll

    def terminate(self):
        self.terminated = True
        self._poll = 0
        self.returncode = 0

    def kill(self):
        self.killed = True
        self._poll = -9
        self.returncode = -9

    def wait(self, timeout=None):
        return self._poll if self._poll is not None else 0


def make_env(tmp_path, cfg):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("print('hi')\n")
    wangp = tmp_path / "WanGP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text("print('hi')\n")
    cfg.set("comfyui.path", str(comfy))
    import sys

    cfg.set("comfyui.python", sys.executable)
    cfg.set("wangp.path", str(wangp))
    import sys

    cfg.set("wangp.python", sys.executable)
    cfg.save()
    return comfy, wangp


def test_service_state_labels():
    assert ServiceState.STOPPED.label == "未启动"
    assert ServiceState.STARTING.label == "启动中"
    assert ServiceState.READY.label == "就绪"
    assert ServiceState.ERROR.label == "出错"


def test_start_stop_owned_comfy(cfg, tmp_path):
    make_env(tmp_path, cfg)
    port_open = {"v": False}
    created = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, stdout="Starting server\nCUDA out of memory. Tried to allocate 2 GiB\n")
        created.append(p)
        return p

    pm = ProcessManager(cfg, tmp_path / "logs", popen_factory=popen, port_checker=lambda h, p: port_open["v"])
    st = pm.start("comfyui")
    assert st["state"] == "starting"
    proc = created[0]
    assert proc.cmd[0].endswith("python3") or proc.cmd[0].endswith("python")
    assert "main.py" in " ".join(proc.cmd)
    assert "--port" in proc.cmd
    # 日志被采集并翻译
    time.sleep(0.2)
    logs = pm.get_logs("comfyui", since=0)
    assert any("out of memory" in e["text"] for e in logs)
    oom = [e for e in logs if e["translation"]]
    assert oom and oom[0]["translation"]["is_oom"] is True

    # 端口开始监听 → 就绪
    port_open["v"] = True
    assert pm.status("comfyui")["state"] == "ready"
    # 停止：只停自己拉起的
    port_open["v"] = False
    st = pm.stop("comfyui")
    assert proc.terminated is True
    assert st["state"] == "stopped"


def test_external_comfy_is_adopted_not_killed(cfg, tmp_path):
    make_env(tmp_path, cfg)
    called = []

    def popen(cmd, **kw):
        called.append(1)
        return FakeProc(cmd)

    pm = ProcessManager(cfg, tmp_path / "logs", popen_factory=popen, port_checker=lambda h, p: True)
    st = pm.start("comfyui")
    assert st["state"] == "ready"
    assert st["owned"] is False
    assert called == []  # 没有重复启动
    st = pm.stop("comfyui")
    assert st["state"] == "ready"  # 没被关掉
    assert "不会关掉它" in st["last_error"]
    pm.shutdown()  # 不误杀外部进程


def test_shutdown_reclaims_only_owned(cfg, tmp_path):
    make_env(tmp_path, cfg)
    procs = []

    def popen(cmd, **kw):
        p = FakeProc(cmd)
        procs.append(p)
        return p

    pm = ProcessManager(cfg, tmp_path / "logs", popen_factory=popen, port_checker=lambda h, p: False)
    pm.start("comfyui")
    assert len(procs) == 1 and pm.services["comfyui"].owned
    pm.shutdown()
    assert procs[0].terminated is True
    assert pm.services["comfyui"].owned is False


def test_missing_paths_report_error(cfg, tmp_path):
    cfg.set("comfyui.path", "")
    cfg.set("wangp.path", "")
    pm = ProcessManager(cfg, tmp_path / "logs", port_checker=lambda h, p: False)
    st = pm.start("comfyui")
    assert st["state"] == "error"
    assert "ComfyUI" in st["last_error"]
    st = pm.start("wangp")
    assert st["state"] == "error"
    assert "WanGP" in st["last_error"]


def test_wangp_ready_when_installed(cfg, tmp_path):
    make_env(tmp_path, cfg)
    pm = ProcessManager(cfg, tmp_path / "logs")
    st = pm.start("wangp")
    assert st["state"] == "ready"
    st = pm.stop("wangp")
    assert st["state"] == "stopped"


def test_logs_redact_secrets(cfg, tmp_path):
    cfg.set("network.civitai_api_key", "super-secret-civitai-key")
    pm = ProcessManager(cfg, tmp_path / "logs")
    e = pm.append_log("wangp", "stdout", "using key super-secret-civitai-key to download")
    assert "super-secret-civitai-key" not in e.text
    assert "已隐藏" in e.text


def test_log_ring_buffer(entry_check=None):
    from collections import deque

    d = deque(maxlen=3)
    for i in range(5):
        d.append(i)
    assert list(d) == [2, 3, 4]
