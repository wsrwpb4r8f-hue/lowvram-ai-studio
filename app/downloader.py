"""模型下载器：断点续传（HTTP Range）、SHA256 校验、下载前磁盘空间检查、
自动归类目录、优先 .safetensors、拦截 .ckpt/.pt/.pth 等 pickle 风险文件。

安全要点：使用 hf-mirror.com 镜像时绝不把 Hugging Face Token 发给镜像域名！
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

PICKLE_EXTENSIONS = {".ckpt", ".pt", ".pth", ".pkl", ".pickle", ".bin", ".joblib"}
SAFE_EXTENSIONS = {".safetensors", ".gguf", ".onnx"}
MIN_FREE_MARGIN_BYTES = 512 * 1024 * 1024  # 预留 512MB

TYPE_TO_SUBDIR = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "lora": "loras",
    "loras": "loras",
    "locon": "loras",
    "dora": "loras",
    "upscale": "upscale_models",
    "upscaler": "upscale_models",
    "upscale_models": "upscale_models",
    "vae": "vae",
    "unet": "diffusion_models",
    "gguf_unet": "unet",
    "unet_gguf": "unet",
    "diffusion_model": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "text_encoder": "text_encoders",
    "text_encoders": "text_encoders",
    "clip": "text_encoders",
    "clip_vision": "clip_vision",
    "controlnet": "controlnet",
    "embedding": "embeddings",
    "embeddings": "embeddings",
}


class PickleBlockedError(Exception):
    def __init__(self, filename: str, message: str):
        super().__init__(message)
        self.filename = filename
        self.message = message


class DownloadError(Exception):
    pass


def is_pickle_risky(filename: str) -> bool:
    return Path(filename).suffix.lower() in PICKLE_EXTENSIONS


def pickle_warning(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return (
        f"⚠️ 「{filename}」是 {ext} 格式（PyTorch pickle），加载时可能执行恶意代码。"
        "工作台默认拦截此类文件；请优先找同名 .safetensors 版本。"
        "若你确认来源可信（官方仓库/已验证哈希），需要二次确认「我了解风险，仍要下载」才会放行。"
    )


def target_folder(models_root: str | Path, model_type: str, filename: str) -> Path:
    sub = TYPE_TO_SUBDIR.get((model_type or "").lower().strip())
    if not sub:
        sub = "checkpoints" if not is_pickle_risky(filename) else "checkpoints"
    return Path(models_root) / sub


def disk_free_bytes(path: str | Path) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except Exception:
        return 0


def check_space(target_dir: str | Path, needed_bytes: int, margin: int = MIN_FREE_MARGIN_BYTES) -> dict:
    free = disk_free_bytes(target_dir)
    need = int(needed_bytes or 0) + margin
    return {
        "ok": free >= need,
        "free_bytes": free,
        "need_bytes": need,
        "message": (
            f"磁盘空间足够：剩余 {free / 1e9:.1f}GB，需要约 {need / 1e9:.1f}GB（含预留 0.5GB）"
            if free >= need
            else f"磁盘空间不足：剩余 {free / 1e9:.1f}GB，需要约 {need / 1e9:.1f}GB（含预留 0.5GB），请先清理目标盘"
        ),
    }


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def auth_headers(url: str, *, hf_token: str = "", civitai_api_key: str = "") -> dict[str, str]:
    """按域名决定是否附带密钥：hf-mirror / 第三方镜像绝不发 HF Token。"""
    host = (urlparse(url).hostname or "").lower()
    headers: dict[str, str] = {"User-Agent": "LowVRAM-AI-Studio/0.1"}
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {hf_token}"
    if civitai_api_key and (host == "civitai.com" or host.endswith(".civitai.com")):
        headers["Authorization"] = f"Bearer {civitai_api_key}"
    return headers


def is_hf_mirror(url: str, mirror_host: str = "hf-mirror.com") -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == mirror_host or host.endswith("." + mirror_host)


class DownloadTask:
    def __init__(self, task_id: str, url: str, dest: Path, filename: str):
        self.id = task_id
        self.url = url
        self.dest = dest
        self.filename = filename
        self.status = "pending"  # pending/downloading/verifying/done/failed/blocked/cancelled
        self.downloaded = 0
        self.total = 0
        self.sha256 = ""
        self.expected_sha256 = ""
        self.error = ""
        self.risky = is_pickle_risky(filename)
        self.message = ""
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.cancel_event = None
        self.smoke: dict | None = None  # 下载完成后的自动冒烟测试结果（v2.0）

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "url": self.url,
            "filename": self.filename,
            "path": str(self.dest),
            "status": self.status,
            "downloaded": self.downloaded,
            "total": self.total,
            "percent": round(self.downloaded / self.total * 100, 1) if self.total else 0,
            "sha256": self.sha256,
            "expected_sha256": self.expected_sha256,
            "risky": self.risky,
            "error": self.error,
            "message": self.message,
            "smoke": self.smoke,
        }


def preallocate_file(path: str | Path, size_bytes: int) -> dict:
    """下载前预分配磁盘空间（best-effort，不改变文件逻辑大小，不会破坏断点续传）。

    - Linux：libc.fallocate(fd, FALLOC_FL_KEEP_SIZE=1, 0, size) — 预留块但不改 EOF。
    - Windows：SetFileInformationByHandle(FileAllocationInfo=5) — 只设分配大小、不改 EOF。
      （Windows 分支在本沙盒无法实测，未验证，等本机实测；失败不影响下载）
    失败或不支持时返回 ok=False（调用方忽略即可）。
    """
    try:
        size = int(size_bytes or 0)
        if size <= 0:
            return {"ok": False, "method": "none", "detail": "未知大小，无法预分配"}
        p = Path(path)
        if p.exists() and p.stat().st_size > 0:
            return {"ok": False, "method": "none", "detail": "文件已存在，跳过预分配"}
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            GENERIC_WRITE = 0x40000000
            FILE_SHARE_READ = 0x1
            FILE_SHARE_WRITE = 0x2
            OPEN_ALWAYS = 4
            INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

            class FILE_ALLOCATION_INFO(ctypes.Structure):
                _fields_ = [("AllocationSize", ctypes.c_longlong)]

            k32 = ctypes.windll.kernel32
            k32.CreateFileW.restype = wintypes.HANDLE
            h = k32.CreateFileW(str(p), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_ALWAYS, 0, None)
            if not h or h == INVALID_HANDLE_VALUE:
                return {"ok": False, "method": "none", "detail": "CreateFileW 失败"}
            try:
                info = FILE_ALLOCATION_INFO(size)
                ok = k32.SetFileInformationByHandle(wintypes.HANDLE(h), 5, ctypes.byref(info), ctypes.sizeof(info))
                return {"ok": bool(ok), "method": "windows_file_allocation_info" if ok else "none", "detail": "" if ok else f"SetFileInformationByHandle 失败 err={ctypes.GetLastError()}"}
            finally:
                k32.CloseHandle(wintypes.HANDLE(h))
        # POSIX (Linux / macOS)
        import ctypes

        fd = os.open(str(p), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            FALLOC_FL_KEEP_SIZE = 0x01
            res = libc.fallocate(fd, FALLOC_FL_KEEP_SIZE, ctypes.c_longlong(0), ctypes.c_longlong(size))
            if res == 0:
                return {"ok": True, "method": "fallocate_keep_size", "detail": f"已预留 {size} 字节"}
            err = ctypes.get_errno()
            return {"ok": False, "method": "none", "detail": f"fallocate 不支持或失败 errno={err}"}
        finally:
            os.close(fd)
    except Exception as exc:
        return {"ok": False, "method": "none", "detail": f"预分配不可用：{exc}"}


def download_with_resume(
    url: str,
    dest: str | Path,
    *,
    client: httpx.Client | None = None,
    headers: dict[str, str] | None = None,
    expected_sha256: str | None = None,
    chunk_size: int = 1024 * 512,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_retries: int = 2,
    preallocate: bool = True,
) -> dict:
    """下载到 dest.part（Range 续传），成功后校验 SHA256 再改名成 dest；已有 dest 不覆盖。"""
    if urlparse(url).scheme not in ("http", "https"):
        return {"ok": False, "error": "bad_url", "message": "下载地址只支持 http:// 或 https:// 链接"}
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256:
            actual = sha256_file(dest)
            if actual.lower() == expected_sha256.lower():
                return {"ok": True, "path": str(dest), "sha256": actual, "skipped": True, "message": "文件已存在且 SHA256 一致，跳过下载"}
        return {"ok": False, "error": "already_exists", "path": str(dest), "message": f"目标文件已存在：{dest}（为安全起见不覆盖；如需重下请先手动改名/移走）"}
    part = dest.with_suffix(dest.suffix + ".part")
    own_client = client is None
    cli = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=60.0))
    hdrs = dict(headers or {})
    last_prealloc: dict = {"ok": False, "method": "none"}
    try:
        attempt = 0
        while True:
            attempt += 1
            try:
                # 探测大小与是否支持 Range
                total = 0
                accept_ranges = False
                try:
                    head = cli.head(url, headers=hdrs)
                    if head.status_code < 400:
                        total = int(head.headers.get("content-length") or 0)
                        accept_ranges = "bytes" in (head.headers.get("accept-ranges") or "").lower()
                except Exception:
                    pass
                existing = part.stat().st_size if part.exists() else 0
                prealloc: dict = {"ok": False, "method": "none"}
                if preallocate and existing == 0 and total and total >= 64 * 1024 * 1024:
                    # 大文件下载前先向磁盘预分配（不改 EOF，不会影响续传偏移）
                    prealloc = preallocate_file(part, total)
                    last_prealloc.update(prealloc or {})
                req_headers = dict(hdrs)
                mode = "wb"
                start = 0
                if existing > 0:
                    if accept_ranges or total == 0:
                        req_headers["Range"] = f"bytes={existing}-"
                        mode = "ab"
                        start = existing
                    else:
                        # 服务器不支持续传：从头下（只重写 .part 临时文件）
                        existing = 0
                with cli.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code == 416 and existing > 0 and total and existing >= total:
                        pass  # 已经下完
                    elif resp.status_code >= 400:
                        raise DownloadError(f"HTTP {resp.status_code}：下载地址返回错误")
                    else:
                        if resp.status_code == 206:
                            cr = resp.headers.get("content-range") or ""
                            m = re.search(r"/(\d+)$", cr)
                            if m:
                                total = int(m.group(1))
                        elif total == 0:
                            total = int(resp.headers.get("content-length") or 0) + existing
                        if resp.status_code == 200 and start > 0:
                            # 服务器忽略了 Range，从头写
                            mode = "wb"
                            start = 0
                        if cancel_check and cancel_check():
                            return {"ok": False, "error": "cancelled", "message": "已取消下载（.part 保留，可续传）", "part": str(part)}
                        got = start
                        with open(part, mode) as f:
                            for chunk in resp.iter_bytes(chunk_size):
                                if chunk:
                                    f.write(chunk)
                                    got += len(chunk)
                                    if on_progress:
                                        on_progress(got, total)
                                    if cancel_check and cancel_check():
                                        return {"ok": False, "error": "cancelled", "message": "已取消下载（.part 保留，可续传）", "part": str(part)}
                        final_size = part.stat().st_size
                        if total and final_size < total:
                            raise DownloadError(f"下载不完整：{final_size}/{total} 字节，可重试续传")
                break
            except Exception as exc:
                if attempt > max_retries:
                    return {"ok": False, "error": "download_failed", "message": f"下载失败：{exc}", "part": str(part)}
                time.sleep(min(2 * attempt, 5))
        # 校验
        actual = sha256_file(part)
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            bad = part.with_suffix(part.suffix + ".bad")
            try:
                os.replace(part, bad)
            except Exception:
                pass
            return {
                "ok": False,
                "error": "sha256_mismatch",
                "message": f"SHA256 校验失败（期望 {expected_sha256[:16]}…，实际 {actual[:16]}…）；文件已改名为 .bad，未放入模型目录",
                "sha256": actual,
            }
        os.replace(part, dest)
        return {"ok": True, "path": str(dest), "sha256": actual, "size": dest.stat().st_size, "message": "下载并校验完成", "prealloc": last_prealloc}
    finally:
        if own_client:
            cli.close()
