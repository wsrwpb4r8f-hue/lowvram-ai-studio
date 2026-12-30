"""实验性开关区（v2.0.0，默认全部关闭）。

只做「配置占位 + 风险说明 + 配置记录」，**不会**自动安装、不会自动改工作流、
不会默认启用任何实验性加速。所有效果均「未验证，等本机实测」。
"""
from __future__ import annotations

from typing import Any

EXPERIMENTAL_SWITCHES: list[dict[str, Any]] = [
    {
        "id": "nunchaku_fp4",
        "name": "Nunchaku FP4（SVDQuant 4-bit 推理）",
        "risk": "高",
        "needs": "nunchaku 定制 wheel（与 CUDA/PyTorch 版本强绑定）+ 对应模型的 SDXL/FLUX SVDQuant 量化权重",
        "note": "占位：仅在配置里记录开关与说明。工作台不会自动安装 nunchaku，也不会改工作流去加载 Nunchaku 节点。换 torch/cu 版本时极易炸依赖，请单独建环境测试。未验证，等本机实测。",
        "doc": "https://github.com/nunchaku-tech/nunchaku",
    },
    {
        "id": "cachedit",
        "name": "CacheDiT / 缓存加速（TeaCache、First Block Cache 类）",
        "risk": "中",
        "needs": "ComfyUI 侧对应自定义节点或 WanGP 内置缓存选项（不同模型支持度不同）",
        "note": "占位：缓存加速会近似跳步，可能降低细节/让动作发飘；不同模型差异很大。工作台只记录开关，不替你启用。未验证，等本机实测。",
        "doc": "https://docs.comfy.org/",
    },
    {
        "id": "sageattention2",
        "name": "SageAttention2（sage2 注意力）",
        "risk": "中",
        "needs": "sageattention / SageGP 对应 wheel；WanGP 可用 --attention sage2（docs/CLI.md），ComfyUI 侧需另装并重启",
        "note": "占位：WanGP 的 --attention sage2 是已核实 CLI 参数，但 8GB 上稳定性/提速幅度未验证；ComfyUI 侧需自装。启用前先记下回滚点（环境医生会快照 pip freeze）。未验证，等本机实测。",
        "doc": "https://github.com/deepbeepmeep/WanGP/blob/main/docs/CLI.md",
    },
]

SWITCH_IDS = {s["id"] for s in EXPERIMENTAL_SWITCHES}


def catalog(config) -> list[dict]:
    out = []
    for s in EXPERIMENTAL_SWITCHES:
        item = dict(s)
        item["enabled"] = bool(config.get(f"experimental.{s['id']}", False))
        item["unverified"] = True
        item["note"] = item["note"]
        out.append(item)
    return out


def set_switch(config, sid: str, enabled: bool) -> dict:
    if sid not in SWITCH_IDS:
        raise ValueError(f"未知实验性开关：{sid}")
    config.set(f"experimental.{sid}", bool(enabled))
    config.save()
    for s in catalog(config):
        if s["id"] == sid:
            return s
    return {}
