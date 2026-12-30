"""检测_环境与模型 — 独立检测脚本（仅标准库 + 调用 app/doctor.py）。

输出中文报告：终端显示 + 保存 TXT 到 工作目录\\检测报告\\检测报告_时间.txt。
只读：不修改任何东西。用户把 TXT 内容贴回给助手即可。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parent / "程序"):
    if (p / "app").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
        break

from app.config import Config  # noqa: E402
from app import doctor  # noqa: E402


ICON = {"ok": "✅", "warn": "⚠️", "fail": "❌"}


def build_report_text(config, checks: list[dict], inventory: dict, bundle: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("低显存 AI 工作台 — 环境与模型检测报告")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("说明：本报告只读采集，不含任何 API Key；个人路径已打码。未在本机实测的项目以现场检测为准。")
    lines.append("=" * 60)
    lines.append("")
    lines.append("【一、环境检查】")
    for c in checks:
        lines.append(f"{ICON.get(c['status'], '•')} {c['name']}：{c['detail']}")
        if c.get("suggestion") and c["status"] != "ok":
            lines.append(f"    → 建议：{c['suggestion']}")
    lines.append("")
    lines.append("【二、已有模型与 LoRA 清单】")
    lines.append(f"模型目录：{inventory.get('models_dir', '')}（存在={inventory.get('exists')}）")
    for cat, files in (inventory.get("categories") or {}).items():
        lines.append(f"  [{cat}] 共 {len(files)} 个")
        for f in files[:60]:
            extra = "" if f.get("integrity") == "ok" else f"  ⚠️{f.get('integrity')}"
            lines.append(f"    - {f['rel']}  {f['size_gb']}GB{extra}")
        if len(files) > 60:
            lines.append(f"    … 还有 {len(files) - 60} 个（详见 JSON 诊断包）")
    lines.append("")
    lines.append("【三、各盘空间】")
    for d in bundle.get("disks", []):
        lines.append(f"  {d['path']} 剩余 {d.get('free_gb')}GB / 共 {d.get('total_gb')}GB")
    lines.append("")
    lines.append("【四、显卡与显存】")
    for g in bundle.get("gpus", []):
        lines.append(f"  GPU{g.get('index')} {g.get('name')}：显存 {g.get('total_mb')}MB，已用 {g.get('used_mb')}MB，空闲 {g.get('free_mb')}MB")
    if not bundle.get("gpus"):
        lines.append("  （未检测到 NVIDIA GPU / nvidia-smi）")
    lines.append("")
    lines.append("【五、RTX 5070 (sm_120) 关键提醒】")
    lines.append("  - RTX 5070 笔记本 8GB 是 Blackwell (sm_120)：PyTorch 必须 ≥ 2.7.0 + CUDA 12.8 (cu128) 或更新；")
    lines.append("    cu124/cu126 不含 sm_120 内核，会报 'sm_120 is not compatible' / 'no kernel image is available'。")
    lines.append("  - 官方现推荐 cu130（需 NVIDIA 驱动 ≥ 580）；WanGP 推荐 Python 3.11 + PyTorch 2.10 + CUDA 13/13.1。")
    lines.append("  - 上面「PyTorch / CUDA」一项会检查 torch.cuda.get_arch_list() 是否包含 'sm_120'。")
    lines.append("")
    lines.append("【六、如何把报告发回给助手】")
    lines.append(f"  1. 本报告已保存为 TXT（见下方路径）和 JSON 诊断包；")
    lines.append("  2. 打开 TXT 全选复制，直接粘贴发给助手即可（不含密钥）。")
    lines.append("")
    lines.append(f"报告文件：{bundle.get('_txt_path', '')}")
    lines.append(f"JSON 诊断包：{bundle.get('_json_path', '')}")
    return "\n".join(lines)


def main(report_dir: str | None = None, config_path: str | None = None) -> int:
    config = Config(config_path=config_path)
    checks = doctor.run_checks(config)
    inventory = doctor.scan_models(config.comfy_models_dir())
    bundle = doctor.build_diagnostic_bundle(config, checks, inventory)
    # 附加详情
    gpu = None
    try:
        from app.vram import GpuMonitor

        gpu = GpuMonitor().query()
    except Exception:
        gpu = {"available": False, "gpus": []}
    bundle["gpus"] = gpu.get("gpus", [])
    bundle["gpu_note"] = gpu.get("note", "")
    disk_roots = ["C:\\", "E:\\"] if os.name == "nt" else ["/"]
    bundle["disks"] = [doctor.disk_info(d) for d in disk_roots]
    out_dir = Path(report_dir) if report_dir else (Path(config.work_root) / "检测报告")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    txt_path = out_dir / f"检测报告_{stamp}.txt"
    json_path = out_dir / f"诊断包_{stamp}.json"
    bundle["_txt_path"] = str(txt_path)
    bundle["_json_path"] = str(json_path)
    txt = build_report_text(config, checks, inventory, bundle)
    txt_path.write_text(txt, encoding="utf-8")
    # JSON 诊断包不写内部字段
    bundle_out = {k: v for k, v in bundle.items() if not k.startswith("_")}
    json_path.write_text(json.dumps(bundle_out, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        print(txt)
    except UnicodeEncodeError:
        print(txt.encode("utf-8", "replace").decode("gbk", "replace"))
    return 0


if __name__ == "__main__":
    rp = sys.argv[1] if len(sys.argv) > 1 else None
    sys.exit(main(report_dir=rp))
