"""子进程管理：启停 ComfyUI / WanGP，状态灯，日志环形缓冲 + 报错翻译。

铁律：
- 工作台只回收「自己拉起来的」子进程；用户自己单独开着的 ComfyUI/WanGP 绝不误杀。
- 不删除任何文件（日志也只是追加写）。
"""
from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from . import error_translator
from .security import redact_text


class ServiceState(str, Enum):
    STOPPED = "stopped"      # 未启动
    STARTING = "starting"    # 启动中
    READY = "ready"          # 就绪
    ERROR = "error"          # 出错
    RUNNING_TASK = "busy"    # 运行任务中（WanGP 按需）

    @property
    def label(self) -> str:
        return {
            "stopped": "未启动",
            "starting": "启动中",
            "ready": "就绪",
            "error": "出错",
            "busy": "运行任务中",
        }[self.value]


def is_port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


class PythonResolutionError(RuntimeError):
    """v4.1.0：ComfyUI / WanGP 的 Python 路径或依赖校验失败（绝不静默回退到工作台 venv）。"""


def _python_has_module(python_exe: str, module: str, timeout: float = 20.0) -> tuple[bool, str]:
    """用 importlib.util.find_spec 快速检查模块是否存在（不真正 import torch，避免慢与副作用）。"""
    code = "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec(%r) is not None else 3)" % module
    try:
        res = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        return False, f"无法运行 {python_exe}：{exc}"
    if res.returncode == 0:
        return True, ""
    detail = (res.stderr or res.stdout or "").strip()
    return False, (detail.splitlines()[-1] if detail else f"退出码 {res.returncode}")


def _python_candidates(install_dir: str) -> list[Path]:
    if not install_dir:
        return []
    base = Path(install_dir)
    rels = (
        "python_embeded/python.exe",
        "python_embeded/python",
        "venv/Scripts/python.exe",
        ".venv/Scripts/python.exe",
        "env_venv/Scripts/python.exe",
        "venv/bin/python",
        ".venv/bin/python",
        "env_venv/bin/python",
    )
    out = [base / r for r in rels]
    # ComfyUI_windows_portable 布局：python_embeded 与 ComfyUI 文件夹同级
    out.append(base.parent / "python_embeded" / "python.exe")
    out.append(base.parent / "python_embeded" / "python")
    return out


def resolve_python_strict(explicit: str, install_dir: str, *, role: str = "comfyui") -> str:
    """解析并验证 ComfyUI / WanGP 使用的 Python（v4.1.0）。

    规则：
    - 显式配置了 ``comfyui.python`` / ``wangp.python``：路径不存在、不是文件、或缺必需模块
      （ComfyUI=``yaml``，WanGP=``torch``）时，直接报错并点名具体路径与缺什么；
    - 未显式配置：只在安装目录里的自带 Python（python_embeded / venv / .venv / env_venv）中找；
      找不到或模块缺也直接报错；**绝不静默回退到工作台自己的 venv**。
    """
    role_label = "ComfyUI" if role == "comfyui" else "WanGP"
    cfg_key = "comfyui.python" if role == "comfyui" else "wangp.python"
    module = "yaml" if role == "comfyui" else "torch"
    hint = "PyYAML，pip install pyyaml" if module == "yaml" else "PyTorch（按 WanGP 官方说明安装对应 CUDA 版本的 torch）"
    explicit = str(explicit or "").strip()
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise PythonResolutionError(
                f"{role_label} 配置的 Python 路径不存在：{explicit}（配置项 {cfg_key}）。"
                f"请到「设置」改成真实存在的 python.exe（如 {role_label} 目录下的 python_embeded\\python.exe 或 venv\\Scripts\\python.exe），"
                f"或清空 {cfg_key} 让工作台自动探测；已停止启动，不会静默改用工作台自己的 venv。"
            )
        if p.is_dir():
            raise PythonResolutionError(
                f"{role_label} 配置的 {cfg_key} 是文件夹而不是 python.exe：{explicit}。请改填具体的 python.exe 路径。"
            )
        ok, detail = _python_has_module(explicit, module)
        if not ok:
            raise PythonResolutionError(
                f"{role_label} 的 Python（{explicit}）缺少必需模块 {module}（{hint}）。"
                f"请改用装好 {role_label} 依赖的 Python，或在它里面 pip install 装上；详情：{detail}。（配置项 {cfg_key}；未回退到工作台 venv）"
            )
        return explicit
    found = [c for c in _python_candidates(install_dir) if c.exists() and c.is_file()]
    if not found:
        raise PythonResolutionError(
            f"在 {role_label} 目录（{install_dir or '未设置'}）里没找到自带的 python（已找 python_embeded / venv / .venv / env_venv），"
            f"且未配置 {cfg_key}。请到「设置」填写 {role_label} 使用的 python.exe；不会静默回退到工作台自己的 venv。"
        )
    chosen = str(found[0])
    ok, detail = _python_has_module(chosen, module)
    if not ok:
        raise PythonResolutionError(
            f"{role_label} 自动找到的 Python（{chosen}）缺少必需模块 {module}（{hint}），详情：{detail}。"
            f"请到「设置」的 {cfg_key} 指向装好 {role_label} 依赖的 python.exe。"
        )
    return chosen


def resolve_service_python(config, service: str) -> str:
    """从 config 解析 ComfyUI / WanGP 的 Python（供 ProcessManager 与 WangPFacade 共用）。"""
    if service == "wangp":
        return resolve_python_strict(config.get("wangp.python", ""), config.get("wangp.path", ""), role="wangp")
    return resolve_python_strict(config.get("comfyui.python", ""), config.get("comfyui.path", ""), role="comfyui")


@dataclass
class LogEntry:
    ts: float
    stream: str
    text: str
    translation: dict | None = None

    def to_dict(self) -> dict:
        return {"ts": self.ts, "stream": self.stream, "text": self.text, "translation": self.translation}


@dataclass
class ManagedService:
    name: str
    label: str
    kind: str  # "http" 常驻 | "cli" 按需
    state: ServiceState = ServiceState.STOPPED
    pid: int | None = None
    owned: bool = False
    proc: Any = None
    last_error: str = ""
    last_activity: float = 0.0
    extra: dict = field(default_factory=dict)


class ProcessManager:
    def __init__(
        self,
        config,
        log_dir: Path,
        popen_factory: Callable = subprocess.Popen,
        port_checker: Callable[[str, int], bool] = is_port_open,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.popen = popen_factory
        self.port_checker = port_checker
        self.clock = clock
        self.services: dict[str, ManagedService] = {
            "comfyui": ManagedService("comfyui", "ComfyUI", "http"),
            "wangp": ManagedService("wangp", "WanGP", "cli"),
        }
        self._logs: dict[str, deque] = {n: deque(maxlen=2000) for n in self.services}
        self._lock = threading.RLock()
        self._log_files: dict[str, Any] = {}

    # ---------------- 日志 ----------------
    def _log_file(self, name: str):
        if name not in self._log_files:
            p = self.log_dir / f"{name}.log"
            # 追加写，不删除旧日志
            self._log_files[name] = open(p, "a", encoding="utf-8", errors="replace")
        return self._log_files[name]

    def append_log(self, name: str, stream: str, line: str) -> LogEntry:
        line = line.rstrip("\r\n")
        secrets_list = [
            self.config.get("network.civitai_api_key", ""),
            self.config.get("network.hf_token", ""),
        ]
        safe = redact_text(line, secrets_list)
        entry = LogEntry(self.clock(), stream, safe, error_translator.translate_line(safe))
        with self._lock:
            self._logs[name].append(entry)
            try:
                f = self._log_file(name)
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{stream}] {safe}\n")
                f.flush()
            except Exception:
                pass
        return entry

    def get_logs(self, name: str, since: float = 0.0, limit: int = 300) -> list[dict]:
        with self._lock:
            entries = [e for e in self._logs.get(name, []) if e.ts > since]
        return [e.to_dict() for e in entries[-limit:]]

    def _pump_output(self, svc: ManagedService) -> None:
        proc = svc.proc
        if proc is None:
            return

        def reader(stream, stream_name):
            try:
                for raw in iter(stream.readline, ""):
                    if not raw:
                        break
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", "replace")
                    self.append_log(svc.name, stream_name, raw)
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        for st, nm in ((getattr(proc, "stdout", None), "stdout"), (getattr(proc, "stderr", None), "stderr")):
            if st is not None:
                threading.Thread(target=reader, args=(st, nm), daemon=True).start()

    # ---------------- 命令构造 ----------------
    def comfy_command(self) -> list[str] | None:
        comfy = self.config.get("comfyui.path", "")
        if not comfy:
            return None
        main_py = Path(comfy) / "main.py"
        if not main_py.exists():
            return None
        python = self._resolve_python(self.config.get("comfyui.python", ""), comfy, role="comfyui")
        port = int(self.config.get("comfyui.port", 8188))
        cmd = [python, str(main_py), "--listen", "127.0.0.1", "--port", str(port)]
        extra = self.config.get("comfyui.extra_args", []) or []
        if isinstance(extra, str):
            extra = extra.split()
        cmd.extend(str(x) for x in extra)
        return cmd

    def wangp_script_path(self) -> Path | None:
        wp = self.config.get("wangp.path", "")
        if not wp:
            return None
        script = self.config.get("wangp.script", "wgp.py") or "wgp.py"
        p = Path(wp) / script
        return p if p.exists() else None

    def wangp_python(self) -> str:
        return self._resolve_python(self.config.get("wangp.python", ""), self.config.get("wangp.path", ""), role="wangp")

    def _resolve_python(self, explicit: str, install_dir: str, *, role: str = "comfyui") -> str:
        """v4.1.0：严格校验显式/自带 Python 与必需模块（yaml / torch），不再静默回退到工作台 venv。"""
        return resolve_python_strict(explicit, install_dir, role=role)

    # ---------------- 启停 ----------------
    def status(self, name: str) -> dict:
        svc = self.services[name]
        self._refresh(name)
        return {
            "name": svc.name,
            "label": svc.label,
            "state": svc.state.value,
            "state_label": svc.state.label,
            "pid": svc.pid,
            "owned": svc.owned,
            "last_error": svc.last_error,
        }

    def _refresh(self, name: str) -> None:
        svc = self.services[name]
        if svc.kind == "http":
            host, port = self._host_port()
            alive = self.port_checker(host, port)
            if svc.owned and svc.proc is not None and svc.proc.poll() is not None:
                # 自己拉起的进程退出了
                code = svc.proc.returncode
                svc.state = ServiceState.ERROR if code not in (0, None) else ServiceState.STOPPED
                svc.last_error = f"进程已退出（退出码 {code}）"
                svc.proc = None
                svc.owned = False
                svc.pid = None
            if alive:
                if svc.state in (ServiceState.STOPPED, ServiceState.ERROR) and not svc.owned:
                    # 外部已有 ComfyUI 在运行：直接认领为就绪（不拥有，不杀）
                    svc.state = ServiceState.READY
                    svc.extra["external"] = True
                elif svc.state == ServiceState.STARTING:
                    svc.state = ServiceState.READY
            elif svc.state == ServiceState.READY and not svc.owned:
                svc.state = ServiceState.STOPPED
                svc.extra["external"] = False
            elif svc.state == ServiceState.READY and svc.owned and not alive:
                # 自己拉起的还没监听端口：保持 starting 之外的状态，交给 wait_ready
                pass

    def _host_port(self) -> tuple[str, int]:
        url = self.config.get("comfyui.url", "http://127.0.0.1:8188")
        host = "127.0.0.1"
        port = int(self.config.get("comfyui.port", 8188))
        try:
            without = url.split("://", 1)[-1]
            hp = without.split("/", 1)[0]
            if ":" in hp:
                host, p = hp.rsplit(":", 1)
                port = int(p)
        except Exception:
            pass
        return host, port

    def start(self, name: str) -> dict:
        # 串行化启停：避免双击/并发请求重复拉起同一个子进程（第二个进程会覆盖 svc.proc 而泄漏）
        with self._lock:
            svc = self.services[name]
            if name == "wangp":
                return self._start_wangp(svc)
            return self._start_comfy(svc)

    def _start_comfy(self, svc: ManagedService) -> dict:
        host, port = self._host_port()
        if self.port_checker(host, port):
            self._refresh("comfyui")
            svc.state = ServiceState.READY
            svc.extra.setdefault("external", not svc.owned)
            return self.status("comfyui")
        # 已经有一个工作台拉起的 ComfyUI 在启动中（进程还活着）：直接返回状态，不再新开
        if svc.owned and svc.proc is not None and svc.proc.poll() is None:
            return self.status("comfyui")
        try:
            cmd = self.comfy_command()
        except PythonResolutionError as exc:
            svc.state = ServiceState.ERROR
            svc.last_error = str(exc)
            return self.status("comfyui")
        if cmd is None:
            svc.state = ServiceState.ERROR
            svc.last_error = "没找到 ComfyUI 路径（设置里填 ComfyUI 文件夹，里面应有 main.py）"
            return self.status("comfyui")
        env = self.config.subprocess_env()
        creationflags = 0
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            kwargs["creationflags"] = creationflags
        log_path = self.log_dir / "comfyui_subprocess.log"
        log_f = open(log_path, "a", encoding="utf-8", errors="replace")
        cwd = str(Path(self.config.get("comfyui.path")))
        try:
            proc = self.popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **kwargs,
            )
        except Exception as exc:
            svc.state = ServiceState.ERROR
            svc.last_error = f"启动 ComfyUI 失败：{exc}"
            return self.status("comfyui")
        finally:
            # 子进程自己持有管道，父级文件句柄可关
            try:
                log_f.close()
            except Exception:
                pass
        svc.proc = proc
        svc.pid = getattr(proc, "pid", None)
        svc.owned = True
        svc.state = ServiceState.STARTING
        svc.last_error = ""
        svc.last_activity = self.clock()
        self.append_log("comfyui", "system", f"已启动 ComfyUI：{' '.join(cmd)}")
        self._pump_output(svc)
        return self.status("comfyui")

    def wait_ready(self, name: str, timeout: float = 120.0, interval: float = 0.5) -> bool:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            self._refresh(name)
            if self.services[name].state == ServiceState.READY:
                return True
            if self.services[name].state == ServiceState.ERROR:
                return False
            time.sleep(interval)
        svc = self.services[name]
        if svc.state == ServiceState.STARTING:
            svc.state = ServiceState.ERROR
            svc.last_error = f"等待 {svc.label} 就绪超时（{int(timeout)} 秒）"
        return False

    def _start_wangp(self, svc: ManagedService) -> dict:
        """WanGP 不常驻网页：检查安装可用后标为「就绪（按需运行）」。"""
        if not self.config.get("wangp.path"):
            svc.state = ServiceState.ERROR
            svc.last_error = "没找到 WanGP 路径（设置里填 WanGP 文件夹，里面应有 wgp.py）"
            return self.status("wangp")
        script = self.wangp_script_path()
        if script is None:
            svc.state = ServiceState.ERROR
            svc.last_error = f"WanGP 文件夹里没有 {self.config.get('wangp.script', 'wgp.py')}，请检查路径"
            return self.status("wangp")
        svc.state = ServiceState.READY
        svc.last_error = ""
        self.append_log("wangp", "system", "WanGP 检查通过：生视频时按需以独立子进程（CLI headless）运行，不打开/嵌入 WanGP 网页。")
        return self.status("wangp")

    def stop(self, name: str, force: bool = False) -> dict:
        with self._lock:
            return self._stop(name, force)

    def _stop(self, name: str, force: bool = False) -> dict:
        svc = self.services[name]
        if svc.kind == "cli":
            if svc.state in (ServiceState.RUNNING_TASK, ServiceState.STARTING):
                self._terminate(svc, force)
            svc.state = ServiceState.STOPPED
            return self.status(name)
        self._refresh(name)
        if not svc.owned:
            if svc.state == ServiceState.READY:
                svc.last_error = "这个 ComfyUI 是你自己启动的（不是工作台拉起），工作台不会关掉它；可用 /free 释放显存。"
            return self.status(name)
        self._terminate(svc, force)
        svc.state = ServiceState.STOPPED
        svc.owned = False
        svc.pid = None
        svc.proc = None
        svc.extra.pop("external", None)
        self.append_log("comfyui", "system", "已关闭由工作台启动的 ComfyUI 子进程")
        return self.status(name)

    def _terminate(self, svc: ManagedService, force: bool = False) -> None:
        proc = svc.proc
        if proc is None:
            return
        try:
            if force:
                proc.kill()
            else:
                if os.name == "nt":
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                else:
                    proc.terminate()
            try:
                proc.wait(timeout=8 if not force else 3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception:
            pass

    def register_cli_process(self, name: str, proc) -> None:
        """登记一个正在跑的按需任务子进程（如 WanGP 生视频）。"""
        svc = self.services[name]
        svc.proc = proc
        svc.pid = getattr(proc, "pid", None)
        svc.owned = True

    def clear_cli_process(self, name: str) -> None:
        svc = self.services[name]
        svc.proc = None
        svc.pid = None
        svc.owned = False
        if svc.state == ServiceState.RUNNING_TASK:
            svc.state = ServiceState.READY

    def shutdown(self) -> None:
        """关闭工作台时：只回收自己拉起的子进程。"""
        for name, svc in self.services.items():
            if svc.owned and (svc.proc is not None or svc.pid):
                try:
                    self._terminate(svc, force=False)
                except Exception:
                    pass
                svc.proc = None
                svc.owned = False
                svc.pid = None
                svc.state = ServiceState.STOPPED
        for f in self._log_files.values():
            try:
                f.close()
            except Exception:
                pass
