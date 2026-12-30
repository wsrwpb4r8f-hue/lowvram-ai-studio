"""生图 / 生视频 / 音频（配音·配乐）显存互斥。

切换任务类型前：
1. 释放对方的显存（ComfyUI 调 /free；WanGP 停止其子进程；音频任务结束即释放）；
2. 轮询显存，确认空闲显存达到阈值后再开始当前任务；
3. 超时仍不够：若是工作台自己拉起的 ComfyUI 则停掉它再等一次，仍不够就报错给中文原因。
所有回调均可注入，便于无 GPU 沙盒测试。

v3.0.0：新增任务类型 ``audio``（Qwen3-TTS / ACE-Step 1.5 等音频模型必须与
ComfyUI / WanGP 串行，绝不同时加载）。默认仍支持三种类型 image / video / audio，
其他字符串（如 "music"）一律 ValueError。
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

TASK_LABELS = {"image": "生图", "video": "生视频", "audio": "音频（配音/配乐）"}
VALID_TASKS = ("image", "video", "audio")


class GpuBusyError(RuntimeError):
    pass


class GpuMutex:
    def __init__(
        self,
        *,
        free_comfy: Callable[[], Awaitable[Any]] | None = None,
        stop_comfy: Callable[[], Awaitable[Any]] | None = None,
        stop_wangp: Callable[[], Awaitable[Any]] | None = None,
        stop_audio: Callable[[], Awaitable[Any]] | None = None,
        free_mb: Callable[[], float | None] | None = None,
        required_free_mb: float = 6500.0,
        timeout_s: float = 25.0,
        poll_interval_s: float = 1.0,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        log: Callable[[str], Any] | None = None,
    ):
        self.free_comfy = free_comfy
        self.stop_comfy = stop_comfy
        self.stop_wangp = stop_wangp
        self.stop_audio = stop_audio
        self.free_mb = free_mb
        self.required_free_mb = required_free_mb
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self.sleep = sleep
        self.log = log
        self.current: str | None = None
        # 同类型任务可能并发排队（如同时提交两个生图任务）：用引用计数，
        # 只有持有者全部 release 才真正把占用方清空（v4.0.0 修复提前释放竞态）
        self._holders: int = 0
        self.history: list[str] = []
        self._lock = asyncio.Lock()

    def _note(self, msg: str) -> None:
        self.history.append(msg)
        if self.log:
            try:
                self.log(msg)
            except Exception:
                pass

    async def _wait_vram_free(self, label: str) -> bool:
        if self.free_mb is None:
            self._note(f"{label}：无显存监控（无 GPU 或驱动不可用），跳过显存等待")
            return True
        waited = 0.0
        while True:
            free = self.free_mb()
            if free is None:
                self._note(f"{label}：查询不到显存占用，跳过等待")
                return True
            if free >= self.required_free_mb:
                self._note(f"{label}：显存已释放（空闲 {free:.0f}MB ≥ 需要 {self.required_free_mb:.0f}MB）")
                return True
            if waited >= self.timeout_s:
                self._note(f"{label}：等待显存超时（空闲 {free:.0f}MB < 需要 {self.required_free_mb:.0f}MB）")
                return False
            await self.sleep(self.poll_interval_s)
            waited += self.poll_interval_s

    async def _busy_error(self, task: str) -> GpuBusyError:
        label = TASK_LABELS.get(task, task)
        return GpuBusyError(
            f"显存不足：{label}需要约 {self.required_free_mb:.0f}MB 空闲显存，请关闭其他占用显卡的程序（浏览器硬件加速、游戏等）后重试"
        )

    async def _stop_audio_if_any(self) -> None:
        if self.stop_audio is not None:
            try:
                await self.stop_audio()
                self._note("切换前：已停止音频（配音/配乐）子进程")
            except Exception as exc:
                self._note(f"停止音频子进程失败（忽略）：{exc}")

    async def acquire(self, task: str, *, count: bool = False) -> list[str]:
        """task: 'image' | 'video' | 'audio'。返回本次为互斥做的事（中文说明）。

        count=True：同类型并发任务按引用计数持有（JobManager / 音频管线用），
        最后一个持有者 release 才清空占用方；默认 count=False 保持旧语义（同类型幂等）。
        """
        if task not in VALID_TASKS:
            raise ValueError("task 只能是 image、video 或 audio")
        async with self._lock:
            before = len(self.history)
            if self.current == task:
                if count:
                    self._holders = max(0, self._holders) + 1
                return []
            cur = self.current
            if cur == "image" and task == "video":
                # 生图 → 生视频：先让 ComfyUI 卸载模型释放显存
                if self.free_comfy is not None:
                    try:
                        await self.free_comfy()
                        self._note("切换生视频前：已调用 ComfyUI /free 卸载模型释放显存")
                    except Exception as exc:
                        self._note(f"切换生视频前：调用 ComfyUI /free 失败（{exc}），改为等待显存释放")
                ok = await self._wait_vram_free("生视频前检查显存")
                if not ok and self.stop_comfy is not None:
                    try:
                        await self.stop_comfy()
                        self._note("显存仍不够：已停止工作台拉起的 ComfyUI 子进程，再等一次")
                    except Exception as exc:
                        self._note(f"停止 ComfyUI 失败：{exc}")
                    ok = await self._wait_vram_free("停止 ComfyUI 后检查显存")
                if not ok:
                    raise await self._busy_error(task)
            elif cur == "video" and task == "image":
                if self.stop_wangp is not None:
                    await self.stop_wangp()
                    self._note("切换生图前：已停止 WanGP 生视频子进程")
                ok = await self._wait_vram_free("生图前检查显存")
                if not ok:
                    raise await self._busy_error(task)
            elif cur == "audio" and task in ("image", "video"):
                # 音频任务正常结束即释放显存；防御性再等一次
                await self._stop_audio_if_any()
                ok = await self._wait_vram_free(f"切换{TASK_LABELS.get(task, task)}前检查显存")
                if not ok:
                    raise await self._busy_error(task)
            elif cur == "image" and task == "audio":
                # 生图 → 音频：必须先让 ComfyUI 卸载模型并确认显存空闲
                if self.free_comfy is not None:
                    try:
                        await self.free_comfy()
                        self._note("切换音频前：已调用 ComfyUI /free 卸载模型释放显存")
                    except Exception as exc:
                        self._note(f"切换音频前：调用 ComfyUI /free 失败（{exc}），改为等待显存释放")
                ok = await self._wait_vram_free("音频生成前检查显存")
                if not ok and self.stop_comfy is not None:
                    try:
                        await self.stop_comfy()
                        self._note("显存仍不够：已停止工作台拉起的 ComfyUI 子进程，再等一次")
                    except Exception as exc:
                        self._note(f"停止 ComfyUI 失败：{exc}")
                    ok = await self._wait_vram_free("停止 ComfyUI 后检查显存")
                if not ok:
                    raise await self._busy_error(task)
            elif cur == "video" and task == "audio":
                # 生视频 → 音频：停掉 WanGP 子进程并确认显存空闲
                if self.stop_wangp is not None:
                    await self.stop_wangp()
                    self._note("切换音频前：已停止 WanGP 生视频子进程")
                ok = await self._wait_vram_free("音频生成前检查显存")
                if not ok:
                    raise await self._busy_error(task)
            self.current = task
            self._holders = 1 if count else 0
            self._note(f"显存互斥：当前占用方已切换为「{TASK_LABELS.get(task, task)}」")
            return self.history[before:]

    async def release(self, task: str | None = None, *, count: bool = False) -> None:
        """任务完成后释放占用标记（不主动卸载模型）。

        count=True 时按引用计数释放（与 acquire(count=True) 配对）；
        默认语义：current == task 则直接清空，并重置计数。
        """
        async with self._lock:
            if task is None:
                self._holders = 0
                self.current = None
            elif self.current == task:
                if count:
                    self._holders = max(0, int(self._holders)) - 1
                    if self._holders > 0:
                        return
                self._holders = 0
                self.current = None
