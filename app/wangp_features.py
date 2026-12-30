"""WanGP v17 → v24 新特性目录、版本识别与「配置建议卡」（第三轮调研 2026-12-30）。

事实来源（本轮实际查阅官方 README / docs/CLI.md / docs/MODELS.md / docs/SETTINGS.md）：
- v17.17（2026-10-07）MMGP v4 并入；Profile 4 更快更省；H3 VAE Upsampler x2。
- v18.00（2026-10-11）H3 Veda Sparse（需 Triton、NVIDIA CC≥8.0）；RTX 50 Compute Cache。
- v18.19（2026-10-18）H3 LightVAE（BF16 / INT8 ConvRot，12 层解码器）。
- v18.21（2026-10-21）Profile 0（全自动内存档，实验性）。
- v20.00（2026-11-17）Smart Inputs Chunker（Auto）+ VAE Tiling Auto + WGPKernels 1.5.1。
- v20.12（2026-11-22）Extreme Chunker。
- v24.10（2026-12-27）LiveVAE INT8 ConvRot（H3 / Wan 2.2 5B 等）。

诚实边界：上面除了 `--profile` 之外，**CLI 文档没有给出对应命令行开关**（它们位于 WanGP 界面
Configuration > Performance / VRAM Management 或模型变体选择里）。所以本模块只做两件事：
1) 把已核实存在的 CLI 参数（--profile 0/4/4.5/5、--attention 等）真正交给 wgp.py；
2) 其余特性生成「配置建议卡」（hints），并在版本不够时明确降级说明「需 WanGP vX+，等本机实测」。
绝不编造不存在的 CLI 参数。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# 版本号字符串 → 元组
def version_tuple(v: str | None) -> tuple[int, ...]:
    if not v:
        return (0,)
    parts = re.findall(r"\d+", str(v))
    if not parts:
        return (0,)
    return tuple(int(x) for x in parts[:3])


def version_ge(current: str | None, minimum: str) -> bool:
    """当前版本 ≥ 最低要求。current 为空/未知时一律返回 False（保守）。"""
    if not current:
        return False
    a = list(version_tuple(current))
    b = list(version_tuple(minimum))
    n = max(len(a), len(b))
    a += [0] * (n - len(a))
    b += [0] * (n - len(b))
    return tuple(a) >= tuple(b)


# 特性目录：cli=True 的才会真正影响命令行参数
WANGP_FEATURES: list[dict[str, Any]] = [
    {
        "id": "profile_0",
        "name": "Profile 0（全自动内存档，实验性）",
        "min_version": "18.21",
        "cli": True,
        "where": "命令行 --profile 0",
        "note": "Reserved RAM 与空闲显存跟着当前任务走，切换大模型对低内存 PC 更友好；高端机手动选档可能更好。",
    },
    {"id": "profile_4", "name": "Profile 4（推荐档）", "min_version": "0", "cli": True, "where": "命令行 --profile 4", "note": "只把主模型留在 Reserved RAM，分块送 GPU。"},
    {"id": "profile_45", "name": "Profile 4+（省约 1GB 显存，稍慢）", "min_version": "0", "cli": True, "where": "命令行 --profile 4.5", "note": "一次只送一块到 GPU。"},
    {"id": "profile_5", "name": "Profile 5（保险档，最低内存）", "min_version": "0", "cli": True, "where": "命令行 --profile 5", "note": "几乎不留 Reserved RAM，短步数（生图/首轮蒸馏）会慢。"},
    {
        "id": "mmgp_v4",
        "name": "MMGP v4（更快更省显存）",
        "min_version": "17.17",
        "cli": False,
        "where": "随 WanGP 内置；Config > RAM/VRAM Management 选 MMGP Optimized Allocator / Smart Memory Pinning",
        "note": "v17.17 起 MMGP 并入 WanGP 主仓库；15s H3@1080p 从 25GB 降到 11GB（官方口径）。",
    },
    {
        "id": "veda_sparse",
        "name": "H3 Veda Sparse（学习型稀疏注意力，高分辨率/长视频最高约 2× 加速）",
        "min_version": "18.00",
        "cli": False,
        "where": "在 WanGP 模型配置里选对应的 Veda Sparse 变体（FL2VA / Ref2VA，33B/20B）",
        "note": "需 Triton 与 NVIDIA 计算能力 ≥ 8.0（RTX 5070 满足）；Veda 用自己的 attention 模式，不用 CUDA Graphs/编译；细节可能与标准版不同，需对比。",
    },
    {
        "id": "lightvae_int8",
        "name": "H3 LightVAE（12 层解码器，BF16 / INT8 ConvRot）",
        "min_version": "18.19",
        "cli": False,
        "where": "WanGP 生成页的 Video VAE 选择器 → H3 LightVAE INT8 ConvRot",
        "note": "保留原 H3 编码器用于首/尾帧与参考；解码细节可能与完整 VAE 不同。",
    },
    {
        "id": "smart_inputs_chunker",
        "name": "Smart Inputs Chunker（Auto，取代 Attention Head Splitter）",
        "min_version": "20.00",
        "cli": False,
        "where": "WanGP：Configuration > Performance > Smart Inputs Chunker → Auto",
        "note": "官方称 Auto 仅在显存不足时切片，15s H3@1080p 仅 8GB 显存（最坏多 1–2% 时间）；需安装 WGPKernels 1.5.1。未验证，等本机实测。",
    },
    {
        "id": "extreme_chunker",
        "name": "Extreme Chunker（更细切片，峰值更低）",
        "min_version": "20.12",
        "cli": False,
        "where": "Smart Inputs Chunker 的 Extreme 档（Auto 在支持模型上自动降级）",
        "note": "速度可能降 10–30%；需 SageGP 附带的额外内核。未验证，等本机实测。",
    },
    {
        "id": "livevae_int8",
        "name": "LiveVAE INT8 ConvRot（H3 / Wan 2.2 更快编解码）",
        "min_version": "24.10",
        "cli": False,
        "where": "WanGP 生成页：Video VAE → LiveVAE INT8 ConvRot",
        "note": "细节与运动可能和原 VAE 有差异。注意：任务书把 LiveVAE 记在 v20.00，本轮核实其在 v24.10（2026-12-27）才出现。",
    },
    {
        "id": "compute_cache",
        "name": "RTX 50 系 Compute Cache（避免每次启动重编 PTX）",
        "min_version": "18.00",
        "cli": False,
        "where": "WanGP：Config > Performance → WanGP Compute Cache",
        "note": "Blackwell 每次启动驱动会重新优化内核并写 SSD，勾选后只算一次（最多约 2GB 缓存）。",
    },
]

FEATURE_BY_ID = {f["id"]: f for f in WANGP_FEATURES}

PROFILE_CHOICES = ("0", "4", "4.5", "5")
DEFAULT_PROFILE = "4"

DRAFT_PRESET = {"resolution": "640x384", "frames": 81, "steps": 4}


# ---------------- 版本识别 ----------------
_VER_RE = re.compile(r"WanGP\s*v(\d+(?:\.\d+)+)", re.IGNORECASE)
_VER_RE2 = re.compile(r"\bv(\d{2,3}\.\d{1,2})\b")
_WGP_VERSION_RE = re.compile(r"^\s*WanGP_version\s*=\s*['\"](\d+(?:\.\d+)+)['\"]", re.MULTILINE)
_HEADER_VERSION_RE = re.compile(r"^\s{0,3}#{1,4}\s.*?\bv(\d{2,3}(?:\.\d+)+)\b", re.IGNORECASE | re.MULTILINE)


def _pick_latest(candidates: list[str]) -> str:
    """从多个版本号里取最大的那个（版本号元组比较，24.10 > 18.19）。"""
    vals = [c for c in candidates if c]
    if not vals:
        return ""
    return max(vals, key=version_tuple)


def parse_wangp_version(text: str) -> str:
    """从 README/CHANGELOG/wgp.py 文本里取「最新」版本号。

    v4.1.0 修复：旧实现只看前 4000/6000 字符，而 WanGP 新版 README 前面是介绍和目录，
    “Latest Updates” 里的版本标题在 6000 字之后 → 识别失败后回退到过时的 docs/CHANGELOG.md
    （顶部还停在 v18.19），真机 v24.00 被错认成 v18.19。现在扫全文并取最高版本：
    - wgp.py 的 ``WanGP_version = "24.00"`` 常量；
    - ``WanGP v24.10`` / ``## 24th of December 2026: WanGP v24.00`` 标题；
    - Markdown 标题里的 ``v24.00``。
    """
    if not text:
        return ""
    cands: list[str] = []
    cands.extend(m.group(1) for m in _WGP_VERSION_RE.finditer(text))
    cands.extend(m.group(1) for m in _VER_RE.finditer(text))
    cands.extend(m.group(1) for m in _HEADER_VERSION_RE.finditer(text))
    best = _pick_latest(cands)
    if best:
        return best
    # 最后回退：只扫开头，防长日志里不相干的 vX.Y 干扰
    m2 = _VER_RE2.search(text[:4000])
    return m2.group(1) if m2 else ""


def detect_wangp_version(wangp_path: str | Path | None) -> dict[str, Any]:
    """识别本机 WanGP 版本：优先 wgp.py 里的 WanGP_version 常量，其次 README.md 全文，最后看 CHANGELOG。"""
    if not wangp_path:
        return {"version": "", "source": "", "known": False, "note": "未设置 WanGP 路径"}
    root = Path(wangp_path)
    if not root.exists():
        return {"version": "", "source": "", "known": False, "note": "WanGP 目录不存在"}
    # 1) 最权威：wgp.py 顶部 WanGP_version = "24.00"
    try:
        wgp = root / "wgp.py"
        if wgp.exists():
            with wgp.open("r", encoding="utf-8", errors="ignore") as f:
                head = f.read(200_000)
            m = _WGP_VERSION_RE.search(head)
            if m:
                return {"version": m.group(1), "source": "wgp.py", "known": True, "note": f"从 wgp.py 的 WanGP_version 常量识别到 WanGP v{m.group(1)}"}
    except Exception:
        pass
    # 2) README.md 全文（新版前面是介绍，版本标题在后面）
    for rel in ("README.md", "docs/CHANGELOG.md", "CHANGELOG.md"):
        p = root / rel
        try:
            if p.exists():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                v = parse_wangp_version(txt)
                if v:
                    return {"version": v, "source": rel, "known": True, "note": f"从 {rel} 识别到 WanGP v{v}（取全文最高版本）"}
        except Exception:
            continue
    return {"version": "", "source": "", "known": False, "note": "未能从 WanGP 目录识别版本（不会启用需新版本的功能）"}


# ---------------- Profile / CLI ----------------
def normalize_profile(value: Any) -> str | None:
    """把用户传入的 profile 归一成 0/4/4.5/5；不合法返回 None。"""
    if value is None or value == "":
        return None
    s = str(value).strip().lower()
    if s in ("4+", "4plus"):
        s = "4.5"
    if s in PROFILE_CHOICES:
        return s
    return None


def profile_cli_args(profile: str | None) -> list[str]:
    p = normalize_profile(profile)
    if p is None:
        return []
    return ["--profile", p]


def resolve_video_feature_plan(req: dict, wangp_version: dict | None, config_profile: Any = None) -> dict[str, Any]:
    """根据用户勾选、配置与 WanGP 版本给出：真正生效的 CLI profile、降级说明、配置建议卡。

    v4.1.0：未在请求里指定 profile 时回退到 config.video.profile；仍未设置则默认 "4"
    （8GB 显存推荐档），不再返回 None 导致 WanGP 丢失 --profile 4。
    """
    wv = (wangp_version or {}).get("version") or ""
    known = bool((wangp_version or {}).get("known"))
    degraded: list[str] = []
    hints: list[dict] = []
    enabled: list[str] = []

    # 1) Profile
    requested_profile = normalize_profile(req.get("profile"))
    low_vram = bool(req.get("low_vram", False))
    if requested_profile:
        if requested_profile == "0" and known and not version_ge(wv, FEATURE_BY_ID["profile_0"]["min_version"]):
            degraded.append(f"本机 WanGP v{wv} 早于 v18.21，Profile 0 不可用 → 已回退到 Profile 4")
            profile = "4"
        else:
            profile = requested_profile
    elif low_vram:
        profile = "4.5"
    else:
        # config.video.profile 回退（默认 4）；无效值也退回 4
        profile = normalize_profile(config_profile) or DEFAULT_PROFILE
    if profile == "0":
        enabled.append("profile_0")
        if not known:
            hints.append(_hint("profile_0", "版本未知：Profile 0 需 WanGP v18.21+；若你的版本较旧，WanGP 会忽略或报错，请改回 Profile 4"))
    if profile in ("4", "4.5", "5"):
        enabled.append({"4": "profile_4", "4.5": "profile_45", "5": "profile_5"}[profile])

    # 2) 需要新版 WanGP 的界面特性（只给建议卡 + 版本门控）
    wants = {
        "smart_inputs_chunker": str(req.get("smart_inputs_chunker", "auto")).lower() in ("auto", "on", "1", "true"),
        "extreme_chunker": bool(req.get("extreme_chunker", False)),
        "veda_sparse": bool(req.get("veda_sparse", False)),
        "livevae_int8": bool(req.get("livevae_int8", False)),
        "lightvae_int8": bool(req.get("lightvae_int8", False)),
        "mmgp_v4": bool(req.get("mmgp_v4", True)),
    }
    for fid, wanted in wants.items():
        if not wanted:
            continue
        feat = FEATURE_BY_ID[fid]
        if known and not version_ge(wv, feat["min_version"]):
            degraded.append(f"{feat['name']} 需 WanGP v{feat['min_version']}+（本机识别为 v{wv}），已降级：本次不启用，只保留建议卡")
            continue
        enabled.append(fid)
        suffix = "" if known else "（本机版本未知，未验证，等本机实测）"
        hints.append(_hint(fid, feat["note"] + suffix))
        if fid == "smart_inputs_chunker" and req.get("extreme_chunker"):
            # Extreme 依赖 Smart Inputs Chunker，单独由循环处理
            pass

    if req.get("draft_preview"):
        enabled.append("draft_preview")
    if req.get("refine_2x"):
        enabled.append("refine_2x")

    return {
        "profile": profile,
        "enabled": enabled,
        "degraded": degraded,
        "hints": hints,
        "wangp_version": wv,
        "version_known": known,
        "unverified": True,
    }


def _hint(fid: str, note: str) -> dict:
    f = FEATURE_BY_ID[fid]
    return {
        "feature": fid,
        "title": f["name"],
        "min_version": f["min_version"],
        "where": f["where"],
        "note": note,
    }


def draft_params(base: dict) -> dict:
    """草稿快速预览：低分辨率 + 少帧 + 少步，只为确认构图/运动趋势。"""
    p = dict(base)
    p["resolution"] = DRAFT_PRESET["resolution"]
    p["width"], p["height"] = 640, 384
    p["frames"] = DRAFT_PRESET["frames"]
    p["steps"] = DRAFT_PRESET["steps"]
    p["draft"] = True
    return p


def refine_params(draft: dict, *, target_resolution: str | None = None) -> dict:
    """「2× 细化」：把草稿档升到正式档（默认 2× 草稿分辨率，封顶 1280x720，8GB 很紧）。"""
    p = dict(draft)
    if target_resolution:
        res = str(target_resolution).lower()
    else:
        w, h = int(draft.get("width") or 640), int(draft.get("height") or 384)
        w2, h2 = min(w * 2, 1280), min(h * 2, 720)
        res = f"{w2}x{h2}"
    try:
        w, h = [int(x) for x in res.split("x")[:2]]
    except Exception:
        w, h = 1280, 720
        res = "1280x720"
    p["resolution"] = res
    p["width"], p["height"] = w, h
    p["frames"] = max(int(draft.get("frames") or 81), 81)
    p["steps"] = max(int(draft.get("steps") or 4) * 2, 8)
    p["draft"] = False
    p["refined_from_draft"] = True
    return p


def config_hints_for_ui() -> list[dict]:
    """给前端展示的完整特性目录（含版本要求与位置）。"""
    return [dict(f) for f in WANGP_FEATURES]
