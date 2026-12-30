"""爆显存（OOM）自动重试：最多 3 次，依次 ① 开低显存 ② 降分辨率 ③ 减帧数/步数。

每次改动都生成中文说明（changes），调用方把说明写到界面和 .json 记录里。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from .error_translator import is_oom_text


def _round8(v: float, minimum: int = 256) -> int:
    return max(minimum, int(round(v / 8.0)) * 8)


@dataclass
class RetryAdjustment:
    attempt: int  # 第几次重试（1 起）
    changes: list[str]
    params: dict


def build_retry_ladder(params: dict, kind: str) -> list[RetryAdjustment]:
    """生成 3 级降参方案（不改动传入的 params）。

    params 可用字段：width, height, steps, frames, low_vram, tiled_vae, quantize,
                    low_vram_level, prefer_quantized, batch_size
    kind: 'image' | 'video'
    """
    ladder: list[RetryAdjustment] = []
    cur = copy.deepcopy(params)

    # ① 开低显存选项
    # 注意（ComfyUI v0.16+ 官方说明）：--lowvram 在「动态显存 Dynamic VRAM」开启时是空操作，
    # --novram/--highvram/--gpu-only/--cpu 还会悄悄关掉动态显存导致更易 OOM。
    # 所以新版优先用 --reserve-vram 预留显存余量；旧版 ComfyUI 才回退到 --lowvram。
    p1 = copy.deepcopy(cur)
    changes1: list[str] = []
    if kind == "video":
        if int(p1.get("low_vram_level") or 0) < 1:
            p1["low_vram_level"] = 1
            p1["low_vram"] = True
            changes1.append("WanGP 低显存参数：--profile 4.5 --quantize-transformer true --attention sdpa")
    elif not p1.get("low_vram"):
        p1["low_vram"] = True
        p1["reserve_vram_gb"] = max(float(p1.get("reserve_vram_gb") or 0), 1.5)
        changes1.append("开启低显存策略：新版 ComfyUI 用 --reserve-vram 1.5（动态显存下 --lowvram 已无效）；旧版自动回退 --lowvram")
    if not p1.get("tiled_vae"):
        p1["tiled_vae"] = True
        changes1.append("VAE 解码改为分块（tiled VAE）")
    if kind == "image" and not p1.get("prefer_quantized"):
        p1["prefer_quantized"] = True
        changes1.append("优先使用量化版模型（FP8/GGUF Q4）")
    if not changes1:
        p1["low_vram"] = True
        changes1.append("进一步压缩显存（强制低显存模式）")
    if p1.get("batch_size", 1) != 1:
        p1["batch_size"] = 1
        changes1.append("批量数改为 1")
    ladder.append(RetryAdjustment(1, changes1, p1))

    # ② 降分辨率（×0.75，对齐 8 的倍数）
    p2 = copy.deepcopy(p1)
    changes2: list[str] = []
    w, h = p2.get("width"), p2.get("height")
    if w and h:
        nw, nh = _round8(w * 0.75, 256), _round8(h * 0.75, 256)
        if nw != w or nh != h:
            p2["width"], p2["height"] = nw, nh
            changes2.append(f"分辨率降为 {nw}×{nh}（原 {w}×{h} 的 75%）")
    if kind == "video" and p2.get("resolution"):
        try:
            sw, sh = [int(x) for x in str(p2["resolution"]).lower().split("x")]
            nw, nh = _round8(sw * 0.75, 256), _round8(sh * 0.75, 256)
            if f"{nw}x{nh}" != str(p2["resolution"]).lower():
                p2["resolution"] = f"{nw}x{nh}"
                p2["width"], p2["height"] = nw, nh
                changes2.append(f"视频分辨率降为 {nw}×{nh}")
        except Exception:
            pass
    if not changes2:
        # 已经很小：这一步改为减步数（若步数已锁定，如 FastH3-Omni 固定 8 步，则只开低显存）
        st = int(p2.get("steps") or 20)
        if p2.get("steps_locked"):
            changes2.append("分辨率已是下限；步数已锁定（FastH3-Omni 固定 8 步蒸馏），不降步数")
        else:
            nst = max(4, int(st * 0.7))
            p2["steps"] = nst
            changes2.append(f"分辨率已是下限，改为步数 {st} → {nst}")
    ladder.append(RetryAdjustment(2, changes2, p2))

    # ③ 减帧数 / 步数
    p3 = copy.deepcopy(p2)
    changes3: list[str] = []
    if kind == "image":
        p3["low_vram_legacy"] = True
    st = int(p3.get("steps") or (8 if kind == "video" else 20))
    if kind == "video":
        fr = p3.get("frames")
        if isinstance(fr, int) and fr > 17:
            nf = max(17, int(fr * 0.6))
            if nf != fr:
                p3["frames"] = nf
                changes3.append(f"视频帧数 {fr} → {nf}（时长缩短约 40%）")
        nst = max(4, int(st * 0.75))
        if p3.get("steps_locked"):
            changes3.append("步数已锁定（FastH3-Omni 固定 8 步蒸馏），不降步数")
        elif nst != st:
            p3["steps"] = nst
            changes3.append(f"采样步数 {st} → {nst}")
        p3["low_vram_level"] = max(int(p3.get("low_vram_level") or 0), 2)
        changes3.append("WanGP 最低显存档：--profile 5 --perc-reserved-mem-max 0.4 --max-vram 8 --max-ram 24")
    else:
        nst = max(4, int(st * 0.6))
        if nst != st:
            p3["steps"] = nst
            changes3.append(f"采样步数 {st} → {nst}")
        w, h = p3.get("width"), p3.get("height")
        if w and h:
            nw, nh = _round8(w * 0.8, 256), _round8(h * 0.8, 256)
            if nw != w or nh != h:
                p3["width"], p3["height"] = nw, nh
                changes3.append(f"分辨率再降到 {nw}×{nh}")
    if not changes3:
        changes3.append("已到最低参数档，尝试清理显存缓存后重试")
    ladder.append(RetryAdjustment(3, changes3, p3))
    return ladder


@dataclass
class AttemptRecord:
    attempt: int  # 0 = 第一次原参数；1..3 = 第 N 次重试
    params: dict
    changes: list[str] = field(default_factory=list)
    error: str = ""
    ok: bool = False

    def to_dict(self) -> dict:
        return {"attempt": self.attempt, "params": self.params, "changes": self.changes, "error": self.error, "ok": self.ok}


@dataclass
class RetryOutcome:
    success: bool
    result: Any = None
    final_params: dict = field(default_factory=dict)
    attempts: list[AttemptRecord] = field(default_factory=list)
    error: str = ""

    @property
    def changes_log(self) -> list[str]:
        out: list[str] = []
        for a in self.attempts:
            if a.changes:
                out.append(f"第 {a.attempt} 次重试：" + "；".join(a.changes))
        return out

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "final_params": self.final_params,
            "attempts": [a.to_dict() for a in self.attempts],
            "changes_log": self.changes_log,
            "error": self.error,
        }


def _exc_is_oom(exc: Exception) -> bool:
    if getattr(exc, "is_oom", False):
        return True
    return is_oom_text(str(exc))


def run_with_oom_retry(
    attempt_fn: Callable[[dict], Any],
    params: dict,
    kind: str,
    *,
    max_retries: int = 3,
    on_change: Callable[[int, list[str], dict], Any] | None = None,
    before_retry: Callable[[dict], Any] | None = None,
) -> RetryOutcome:
    """同步重试循环。

    attempt_fn(params) 成功返回结果；OOM 抛异常（异常信息含 out of memory，或异常带 is_oom=True）。
    非 OOM 异常直接失败，不重试。最多重试 max_retries（默认 3）次。
    """
    ladder = build_retry_ladder(params, kind)[:max_retries]
    outcome = RetryOutcome(success=False, final_params=copy.deepcopy(params))
    current = copy.deepcopy(params)
    pending_changes: list[str] = []
    retry_idx = 0
    attempt_no = 0
    while True:
        rec = AttemptRecord(attempt=attempt_no, params=copy.deepcopy(current), changes=pending_changes)
        try:
            result = attempt_fn(copy.deepcopy(current))
            rec.ok = True
            outcome.attempts.append(rec)
            outcome.success = True
            outcome.result = result
            outcome.final_params = copy.deepcopy(current)
            return outcome
        except Exception as exc:
            rec.error = str(exc)
            outcome.attempts.append(rec)
        if _exc_is_oom(Exception(rec.error)) and retry_idx < len(ladder):
            adj = ladder[retry_idx]
            retry_idx += 1
            attempt_no += 1
            current = copy.deepcopy(adj.params)
            pending_changes = list(adj.changes)
            for hook, args in ((before_retry, (current,)), (on_change, (adj.attempt, adj.changes, current))):
                if hook:
                    try:
                        hook(*args)
                    except Exception:
                        pass
            continue
        outcome.error = rec.error
        outcome.final_params = copy.deepcopy(current)
        if retry_idx >= len(ladder) and _exc_is_oom(Exception(rec.error)):
            outcome.error = f"已重试 {retry_idx} 次仍然爆显存（最后一次改动已生效），建议换更小的模型或更低分辨率"
        return outcome


async def run_with_oom_retry_async(
    attempt_fn: Callable[[dict], Any],
    params: dict,
    kind: str,
    *,
    max_retries: int = 3,
    on_change: Callable[[int, list[str], dict], Any] | None = None,
    before_retry: Callable[[dict], Any] | None = None,
) -> RetryOutcome:
    """异步重试循环（attempt_fn 可以是协程函数；hook 也可返回协程）。"""
    import inspect

    async def maybe_await(v):
        if inspect.isawaitable(v):
            return await v
        return v

    ladder = build_retry_ladder(params, kind)[:max_retries]
    outcome = RetryOutcome(success=False, final_params=copy.deepcopy(params))
    current = copy.deepcopy(params)
    pending_changes: list[str] = []
    retry_idx = 0
    attempt_no = 0
    while True:
        rec = AttemptRecord(attempt=attempt_no, params=copy.deepcopy(current), changes=pending_changes)
        try:
            result = await maybe_await(attempt_fn(copy.deepcopy(current)))
            rec.ok = True
            outcome.attempts.append(rec)
            outcome.success = True
            outcome.result = result
            outcome.final_params = copy.deepcopy(current)
            return outcome
        except Exception as exc:
            rec.error = str(exc)
            outcome.attempts.append(rec)
        if _exc_is_oom(Exception(rec.error)) and retry_idx < len(ladder):
            adj = ladder[retry_idx]
            retry_idx += 1
            attempt_no += 1
            current = copy.deepcopy(adj.params)
            pending_changes = list(adj.changes)
            if before_retry:
                try:
                    await maybe_await(before_retry(current))
                except Exception:
                    pass
            if on_change:
                try:
                    await maybe_await(on_change(adj.attempt, adj.changes, current))
                except Exception:
                    pass
            continue
        outcome.error = rec.error
        outcome.final_params = copy.deepcopy(current)
        if retry_idx >= len(ladder) and _exc_is_oom(Exception(rec.error)):
            outcome.error = f"已重试 {retry_idx} 次仍然爆显存（最后一次改动已生效），建议换更小的模型或更低分辨率"
        return outcome
