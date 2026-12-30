"""把常见英文报错翻译成中文人话原因 + 建议。"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Translation:
    title: str
    reason: str
    suggestion: str
    is_oom: bool = False
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# (正则, 翻译)
RULES: list[tuple[str, Translation]] = [
    (
        r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError|HIP out of memory|CUDNN_STATUS_ALLOC_FAILED|Allocation on device|Not enough memory|insufficient memory",
        Translation(
            "显存不足（爆显存 OOM）",
            "显卡的 8GB 显存装不下当前的分辨率/模型/帧数。",
            "工作台会自动重试：① 开启低显存模式 → ② 降低分辨率 → ③ 减少帧数/步数。也可以先关掉其他占显存的程序。",
            is_oom=True,
        ),
    ),
    (
        r"CUDA error: out of memory|Ran out of memory|OutOfMemory",
        Translation("显存不足（爆显存 OOM）", "显卡显存被占满。", "走自动降参重试，或降低分辨率后再试。", is_oom=True),
    ),
    (
        r"Address already in use|Errno 98|Errno 10048|port .* is already in use|OSError: \[WinError 10048\]",
        Translation(
            "端口被占用",
            "要用的端口已经有别的程序（可能是你之前自己开的 ComfyUI）在用了。",
            "如果你本来开着 ComfyUI，工作台会直接连上它，不用再启动；否则换一个端口或关掉占用端口的程序。",
        ),
    ),
    (
        r"Connection refused|ConnectError|Failed to establish a new connection|ECONNREFUSED",
        Translation(
            "连不上本地服务",
            "ComfyUI（或目标服务）还没启动，或者端口不对。",
            "在「工作台」页点「启动 ComfyUI」，等状态灯变绿再试；检查端口设置是否一致。",
        ),
    ),
    (
        r"No module named ['\"]?([\w\.]+)|ModuleNotFoundError: No module named ['\"]?([\w\.]+)",
        Translation(
            "缺少 Python 依赖",
            "当前 Python 环境里没有装某个依赖包。",
            "在「环境医生」里点一键检测，按提示用安装脚本补装（走国内 pip 源）；注意不要装进 C 盘的全局 Python。",
        ),
    ),
    (
        r"FileNotFoundError|No such file or directory|找不到文件|系统找不到指定的路径",
        Translation(
            "找不到文件",
            "模型文件、输入图片或程序路径不对（文件被移动/改名，或磁盘路径写错）。",
            "到「设置」核对 ComfyUI/WanGP 路径和输出目录；到「模型中心」确认模型确实下好放在对应文件夹。",
        ),
    ),
    (
        r"Error while deserializing header|invalid load key|PickleError|unsupported pickle protocol|WeightsUnpickler error|PytorchStreamReader failed|Truncated file|unexpected end of file|EOFError",
        Translation(
            "模型文件损坏或格式不对",
            "模型没下载完整（断点没续完），或者这是不安全的 pickle 老格式文件。",
            "删除前先确认：用「模型中心」的 SHA256 校验重新下完整的 .safetensors 文件；工作台默认拦截 .ckpt/.pt/.pth 等 pickle 文件。",
        ),
    ),
    (
        r"size mismatch|mat1 and mat2 shapes cannot be multiplied|shapes cannot be multiplied|Given groups=|expected.*channels",
        Translation(
            "模型和当前工作流不匹配",
            "比如把 SDXL 的 LoRA 用在了 FLUX 小模型上，或文本编码器配错了。",
            "确认模板选的底模与 LoRA 底模一致（SDXL 配 SDXL、FLUX.2 klein 配 FLUX.2 klein）；不确定就关掉 LoRA 再试。",
        ),
    ),
    (
        r"Killed|MemoryError|std::bad_alloc|Out of RAM|cannot allocate memory",
        Translation(
            "电脑内存不够",
            "32GB 内存被模型加载或其他程序占满，系统强制结束了进程。",
            "关闭浏览器多余标签和别的 AI 工具；生视频时选 Pruned 20B / 量化版本；降低分辨率。",
        ),
    ),
    (
        r"Timed out|ReadTimeout|timeout",
        Translation(
            "等待超时",
            "任务耗时超过了设定的等待时间。",
            "视频生成较慢属正常，可适当调大超时；确认没有卡在下载模型。",
        ),
    ),
    (
        r"Permission denied|Access is denied|WinError 5",
        Translation(
            "没有权限",
            "程序没有写入目标文件夹的权限（比如写 C 盘系统目录，或被杀毒软件拦住）。",
            "确认程序和输出目录都在 E 盘普通文件夹；右键安装脚本「以管理员身份运行」只在必要时用。",
        ),
    ),
    (
        r"No space left on device|磁盘空间不足|Not enough free space|There is not enough space",
        Translation(
            "磁盘空间不足",
            "目标盘剩余空间不够放下模型或成品。",
            "清理目标盘，或在「模型中心/设置」把下载/输出目录换到空间更大的盘。",
        ),
    ),
    (
        r"invalid prompt|Prompt outputs failed validation|Required input is missing|Value not in list|node_errors",
        Translation(
            "工作流参数不被 ComfyUI 接受",
            "模型文件名不在 ComfyUI 的列表里，或某个节点缺参数（常见于模型没装或改名）。",
            "到「设置 → 模型文件名」填写你本机 ComfyUI 里的真实文件名；或到「模型中心」按清单下载缺失模型。",
        ),
    ),
    (
        r"Traceback \(most recent call last\)",
        Translation("程序报错（Python 堆栈）", "程序运行时抛出了异常，具体看下面几行。", "把日志面板里的完整报错贴给助手排查。", severity="warn"),
    ),
]


def translate_text(text: str) -> list[Translation]:
    """输入一段日志/报错，返回命中的全部中文解释（去重）。"""
    if not text:
        return []
    found: list[Translation] = []
    seen = set()
    for pattern, tr in RULES:
        if re.search(pattern, text, flags=re.IGNORECASE):
            key = tr.title
            if key not in seen:
                seen.add(key)
                found.append(tr)
    return found


def is_oom_text(text: str) -> bool:
    if not text:
        return False
    return any(tr.is_oom for tr in translate_text(text)) or bool(
        re.search(r"out of memory|OutOfMemoryError|OutOfMemory", text, re.IGNORECASE)
    )


def translate_line(line: str) -> dict | None:
    """单行日志翻译成前端可显示的字典；没有命中返回 None。"""
    hits = translate_text(line)
    if not hits:
        return None
    tr = hits[0].to_dict()
    tr["original"] = line[:300]
    return tr


def summarize(log_text: str) -> dict | None:
    """取最后一条最相关的报错翻译（优先 OOM / error）。"""
    hits = translate_text(log_text)
    if not hits:
        return None
    for tr in hits:
        if tr.is_oom:
            return tr.to_dict()
    return hits[-1].to_dict()
