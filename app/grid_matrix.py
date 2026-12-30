"""Grid 参数矩阵批量对比器（v3.0.0）。

自由勾选「底模 × LoRA × 采样步数 × CFG × 种子」的笛卡尔积，按安全上限拦住手滑
（默认 60 格，可在设置里改）。每格跑真实生图任务（外部注入 `image_fn`），
支持**断点续跑**（跳过已完成）与**失败跳过**（记录错误继续跑）。

跑完生成一份 **独立、零外链、离线可双击打开** 的对比页：
- 图片以 base64 内嵌（不引用任何本地/网络文件）；
- 按维度筛选（模型 / LoRA / 步数 / CFG / 种子）；
- 点击放大（点图开全屏预览，Esc/点空白关闭）；
- 每格可展开看完整参数与耗时 JSON（真实记录，不是估的）。

真实出图路径未在本沙盒验证（无 ComfyUI），单测用假 `image_fn` 覆盖矩阵/续跑/失败跳过/HTML。
"""
from __future__ import annotations

import asyncio
import base64
import html
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

SCHEMA = "lowvram-grid/3.0"
DIMENSIONS = ("model", "lora", "steps", "cfg", "seed")
DIM_LABELS = {"model": "底模", "lora": "LoRA", "steps": "步数", "cfg": "CFG", "seed": "种子"}
MAX_CELLS_HARD = 400  # 无论如何不允许越过（防止把机器跑成砖）
MAX_IMAGE_BYTES = 8 * 1024 * 1024


class GridError(ValueError):
    pass


def _norm_list(values: Any, cast: Callable | None = None, limit: int = 24, dim: str = "") -> list:
    """去重 + 类型转换；超过单维度上限时**明确报错**（绝不悄悄丢掉用户勾的值）。"""
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        values = [values]
    out = []
    for v in values:
        if v is None or v == "":
            continue
        try:
            vv = cast(v) if cast else str(v).strip()
        except Exception:
            continue
        if vv not in out:
            out.append(vv)
    if len(out) > limit:
        raise GridError(f"{DIM_LABELS.get(dim, dim)}最多支持 {limit} 个值（你填了 {len(out)} 个），请精简后再试")
    return out


def normalize_axes(axes: dict) -> dict:
    """把前端勾选的维度整理成干净的轴；未选的维度不参与笛卡尔积。"""
    if not isinstance(axes, dict):
        raise GridError("axes 必须是对象，例如 {model:[...], steps:[20,30]}")

    def _num(v):
        f = float(v)
        return int(f) if f == int(f) else round(f, 3)

    def _lora_cast(v):
        # 前端可能传 {name, strength} 对象；统一取名字，避免把 dict 字符串当成 LoRA 文件名
        if isinstance(v, dict):
            return str(v.get("name") or v.get("lora") or v.get("filename") or "").strip()
        return str(v).strip()

    norm = {
        "model": _norm_list(axes.get("model") or axes.get("models"), str, 8, "model"),
        "lora": _norm_list(axes.get("lora") or axes.get("loras"), _lora_cast, 8, "lora"),
        "steps": _norm_list(axes.get("steps"), _num, 8, "steps"),
        "cfg": _norm_list(axes.get("cfg"), _num, 8, "cfg"),
        "seed": _norm_list(axes.get("seed") or axes.get("seeds"), _num, 8, "seed"),
    }
    if not any(norm.values()):
        raise GridError("至少要勾选一个维度的值（底模 / LoRA / 步数 / CFG / 种子）")
    return {k: v for k, v in norm.items() if v}


def count_cells(axes: dict) -> int:
    n = 1
    for v in axes.values():
        n *= max(1, len(v))
    return n


def build_matrix(axes: dict, *, max_cells: int = 60, allow_oversize: bool = False) -> dict:
    ax = normalize_axes(axes)
    total = count_cells(ax)
    cap = max(1, min(int(max_cells or 60), MAX_CELLS_HARD))
    if total > cap and not allow_oversize:
        raise GridError(
            f"这次组合共有 {total} 格，超过安全上限 {cap} 格（防止手滑把队列跑炸）。"
            f"请少勾一些值，或到设置里调整「参数矩阵上限」。"
        )
    if total > MAX_CELLS_HARD:
        raise GridError(f"组合 {total} 格超过硬上限 {MAX_CELLS_HARD} 格，请缩小范围")
    combos: list[dict] = [{}]
    for dim in DIMENSIONS:
        vals = ax.get(dim) or []
        if not vals:
            continue
        new = []
        for c in combos:
            for v in vals:
                d = dict(c)
                d[dim] = v
                new.append(d)
        combos = new
    cells = []
    for i, c in enumerate(combos):
        cell = {
            "index": i,
            "label": " · ".join(f"{DIM_LABELS[d]}={c[d]}" for d in DIMENSIONS if d in c) or f"#{i + 1}",
            **{d: c.get(d) for d in DIMENSIONS},
        }
        cell["key"] = cell_key(cell)
        cells.append(cell)
    return {
        "schema": SCHEMA,
        "axes": ax,
        "count": len(cells),
        "max_cells": cap,
        "cells": cells,
        "unverified": True,
    }


def cell_key(cell: dict) -> str:
    parts = []
    for d in DIMENSIONS:
        v = cell.get(d)
        if v not in (None, ""):
            parts.append(f"{d}={v}")
    raw = "|".join(parts) or f"index={cell.get('index')}"
    return re.sub(r"[^0-9A-Za-z=._\-|]+", "_", raw)[:120]


class GridStore:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir) / "grid"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        rid = re.sub(r"[^a-zA-Z0-9_-]", "", run_id or "")
        if not rid:
            raise GridError("run id 不合法")
        return self.dir / f"{rid}.json"

    def save(self, run: dict) -> dict:
        run["updated_at"] = time.time()
        p = self._path(run["id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        return run

    def load(self, run_id: str) -> dict | None:
        try:
            p = self._path(run_id)
        except GridError:
            # 非法 id（如 ".." / "!!!"）：当作不存在 → API 404，不抛 500
            return None
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            cells = obj.get("cells") or []
            out.append(
                {
                    "id": obj.get("id"),
                    "title": obj.get("title"),
                    "count": len(cells),
                    "done": sum(1 for c in cells if c.get("status") == "done"),
                    "failed": sum(1 for c in cells if c.get("status") == "failed"),
                    "status": obj.get("status"),
                    "updated_at": obj.get("updated_at"),
                    "html_path": obj.get("html_path", ""),
                }
            )
        return out

    def delete(self, run_id: str) -> bool:
        try:
            p = self._path(run_id)
        except GridError:
            return False
        if p.exists():
            p.unlink()
            return True
        return False


class GridMatrixRunner:
    """跑矩阵：逐格调用注入的 `image_fn`，持久化每格状态，支持断点续跑。"""

    def __init__(
        self,
        store: GridStore,
        *,
        image_fn: Callable[[dict], Any] | None = None,
        output_dir: str | Path | None = None,
    ):
        self.store = store
        self.image_fn = image_fn
        self.output_dir = Path(output_dir) if output_dir else store.dir / "images"
        self.running: set[str] = set()
        self.stop_flags: set[str] = set()

    # ---------- 创建 ----------
    def create(
        self,
        axes: dict,
        *,
        title: str = "",
        prompt: str = "",
        negative: str = "",
        template_id: str = "",
        aspect: str = "1:1",
        extra: dict | None = None,
        max_cells: int = 60,
        allow_oversize: bool = False,
        wildcard: dict | None = None,
    ) -> dict:
        matrix = build_matrix(axes, max_cells=max_cells, allow_oversize=allow_oversize)
        rid = uuid.uuid4().hex[:10]
        now = time.time()
        cells = []
        for c in matrix["cells"]:
            cells.append(
                {
                    **c,
                    "status": "pending",
                    "image_path": "",
                    "job_id": "",
                    "duration_s": 0.0,
                    "error": "",
                    "params": {},
                }
            )
        run = {
            "schema": SCHEMA,
            "id": rid,
            "title": (title or "参数矩阵对比").strip(),
            "prompt": prompt,
            "negative": negative,
            "template_id": template_id,
            "aspect": aspect,
            "extra": extra or {},
            "wildcard": self._norm_wildcard(wildcard),
            "axes": matrix["axes"],
            "count": matrix["count"],
            "cells": cells,
            "status": "created",
            "html_path": "",
            "created_at": now,
            "updated_at": now,
            "unverified": True,
            "note": "每一格都是真实生图任务（未在本沙盒验证 GPU 路径）；参数与耗时写在该格记录里，不估算。续跑会跳过已完成、重试失败格。",
        }
        self.store.save(run)
        return run

    # ---------- 运行 ----------
    def stop(self, run_id: str) -> None:
        self.stop_flags.add(run_id)

    @staticmethod
    def _norm_wildcard(wc: dict | None) -> dict:
        if not isinstance(wc, dict):
            return {"mode": "off", "seed": 0, "variables": {}}
        mode = str(wc.get("mode") or "off").strip().lower()
        if mode not in ("off", "random", "sequential", "cartesian"):
            mode = "off"
        seed = wc.get("seed")
        try:
            seed = int(seed) if seed not in (None, "") else 0
        except Exception:
            seed = 0
        variables = wc.get("variables") if isinstance(wc.get("variables"), dict) else {}
        return {"mode": mode, "seed": seed, "variables": variables}

    def _request_for(self, run: dict, cell: dict) -> dict:
        req: dict[str, Any] = {
            "prompt": run.get("prompt", ""),
            "aspect": run.get("aspect") or "1:1",
            "template_id": cell.get("model") or run.get("template_id") or "realistic",
            "seed": cell.get("seed") if cell.get("seed") is not None else None,
        }
        wc = self._norm_wildcard(run.get("wildcard"))
        if wc["mode"] != "off":
            # 同一矩阵所有格子用同一个种子展开 → 对比的是参数而不是提示词
            req["wildcards"] = {"mode": wc["mode"], "seed": wc["seed"], "variables": wc["variables"]}
        if run.get("negative"):
            req["negative"] = run["negative"]
        if cell.get("steps") is not None:
            req["steps"] = cell["steps"]
        if cell.get("cfg") is not None:
            req["cfg"] = cell["cfg"]
        if cell.get("lora"):
            lora = cell["lora"]
            req["loras"] = [lora] if isinstance(lora, str) else lora
        for k, v in (run.get("extra") or {}).items():
            if k not in req:
                req[k] = v
        return req

    async def run(
        self,
        run_id: str,
        *,
        skip_failed: bool = True,
        only_pending: bool = True,
        on_progress: Callable[[dict], None] | None = None,
    ) -> dict:
        if run_id in self.running:
            return {"ok": False, "error": "这个矩阵正在运行"}
        run = self.store.load(run_id)
        if not run:
            return {"ok": False, "error": "找不到这个矩阵"}
        if not self.image_fn:
            return {"ok": False, "error": "没有配置出图执行器"}
        self.running.add(run_id)
        run["status"] = "running"
        # 断点续跑：上次被中断时残留的 running 格子重置为 pending（幂等，可重复续跑）
        for cell in run.get("cells") or []:
            if cell.get("status") == "running":
                cell["status"] = "pending"
        self.store.save(run)
        done = skipped = failed = 0
        try:
            for cell in run["cells"]:
                if run_id in self.stop_flags:
                    run["status"] = "stopped"
                    break
                if only_pending and cell.get("status") == "done":
                    skipped += 1
                    continue
                # 失败格在下次「续跑」时重试（skip_failed 只控制「失败是否中断整轮」）
                cell["status"] = "running"
                cell["error"] = ""
                self.store.save(run)
                t0 = time.time()
                try:
                    res = self.image_fn(self._request_for(run, cell))
                    if asyncio.iscoroutine(res):
                        res = await res
                except Exception as exc:
                    res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                cell["duration_s"] = round(time.time() - t0, 2)
                res = res or {}
                if res.get("ok") and res.get("path"):
                    cell["status"] = "done"
                    cell["image_path"] = str(res["path"])
                    cell["job_id"] = res.get("job_id", "")
                    cell["params"] = res.get("params") or self._request_for(run, cell)
                    done += 1
                else:
                    cell["status"] = "failed"
                    cell["error"] = res.get("error", "出图失败")
                    failed += 1
                self.store.save(run)
                if on_progress:
                    try:
                        on_progress({"index": cell["index"], "status": cell["status"], "done": done, "failed": failed})
                    except Exception:
                        pass
                if cell["status"] == "failed" and not skip_failed:
                    run["status"] = "paused"
                    self.store.save(run)
                    return {"ok": False, "error": f"第 {cell['index'] + 1} 格失败，已暂停（skip_failed=false）", "run": run}
            if run["status"] == "running":
                all_done = all(c.get("status") == "done" for c in run["cells"])
                run["status"] = "done" if all_done else ("stopped" if run_id in self.stop_flags else "partial")
            self.store.save(run)
            return {"ok": True, "done": done, "skipped": skipped, "failed": failed, "run": run}
        finally:
            self.running.discard(run_id)
            self.stop_flags.discard(run_id)

    # ---------- 对比页 ----------
    def build_html(self, run_id: str, *, out_path: str | Path | None = None) -> dict:
        run = self.store.load(run_id)
        if not run:
            return {"ok": False, "error": "找不到这个矩阵"}
        cells = [c for c in run.get("cells") or [] if c.get("status") == "done" and c.get("image_path")]
        if not cells:
            return {"ok": False, "error": "还没有任何一格跑出图，先点「开始跑矩阵」"}
        embedded = 0
        total_bytes = 0
        warnings: list[str] = []
        for c in run["cells"]:
            c["data_uri"] = ""
            if c.get("status") != "done" or not c.get("image_path"):
                continue
            p = Path(c["image_path"])
            if not p.is_file():
                c["status"] = "failed"
                c["error"] = "成品文件已被移动或删除"
                continue
            size = p.stat().st_size
            if size > MAX_IMAGE_BYTES:
                warnings.append(f"第 {c['index'] + 1} 格图片 {size / 1048576:.1f}MB 超过 8MB，未内嵌（对比页会缺这张）")
                continue
            mime = "image/png"
            if p.suffix.lower() in (".jpg", ".jpeg"):
                mime = "image/jpeg"
            elif p.suffix.lower() == ".webp":
                mime = "image/webp"
            c["data_uri"] = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")
            embedded += 1
            total_bytes += size
        target = Path(out_path) if out_path else self.store.dir / f"{run_id}_对比页.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        doc = render_compare_html(run, embedded=embedded, total_bytes=total_bytes, warnings=warnings)
        target.write_text(doc, encoding="utf-8")
        run["html_path"] = str(target)
        run["html_embedded"] = embedded
        run["html_bytes"] = len(doc.encode("utf-8"))
        self.store.save(run)
        return {"ok": True, "html_path": str(target), "embedded": embedded, "count": len(cells), "warnings": warnings, "bytes": run["html_bytes"]}


def _filter_values(cells: list[dict], dim: str) -> list[str]:
    seen: list[str] = []
    for c in cells:
        v = c.get(dim)
        if v in (None, ""):
            continue
        s = str(v)
        if s not in seen:
            seen.append(s)
    return seen


def render_compare_html(run: dict, *, embedded: int = 0, total_bytes: int = 0, warnings: list[str] | None = None) -> str:
    """生成**完全自包含**的对比页（无任何外链、无本地资源引用）。"""
    warnings = warnings or []
    cells = run.get("cells") or []
    shown = [c for c in cells if c.get("data_uri")]
    axes = run.get("axes") or {}
    axis_desc = "；".join(f"{DIM_LABELS[d]}：" + "、".join(str(x) for x in axes.get(d) or []) for d in DIMENSIONS if axes.get(d))
    filters = []
    for dim in DIMENSIONS:
        vals = _filter_values(shown, dim)
        if not vals:
            continue
        opts = "".join(f'<option value="{html.escape(v)}">{html.escape(v)}</option>' for v in vals)
        filters.append(
            f'<label class="f"> {DIM_LABELS[dim]} <select data-dim="{dim}"><option value="">全部</option>{opts}</select></label>'
        )
    cards = []
    for c in shown:
        dims = " · ".join(f"{DIM_LABELS[d]}={c.get(d)}" for d in DIMENSIONS if c.get(d) not in (None, ""))
        meta = {
            "index": c.get("index"),
            "model": c.get("model"),
            "lora": c.get("lora"),
            "steps": c.get("steps"),
            "cfg": c.get("cfg"),
            "seed": c.get("seed"),
            "duration_s": c.get("duration_s"),
            "params": c.get("params"),
            "image_path": c.get("image_path"),
            "job_id": c.get("job_id"),
        }
        data_attrs = " ".join(
            f'data-{d}="{html.escape(str(c.get(d)))}"' for d in DIMENSIONS if c.get(d) not in (None, "")
        )
        cards.append(
            f'<figure class="cell" {data_attrs} data-index="{c.get("index")}">'
            f'<img src="{c["data_uri"]}" alt="{html.escape(dims)}" loading="lazy" />'
            f'<figcaption><b>#{int(c.get("index") or 0) + 1}</b> {html.escape(dims)}'
            f'<div class="hint">耗时 {c.get("duration_s") or 0}s</div></figcaption>'
            f'<details><summary>参数与记录 JSON</summary><pre>{html.escape(json.dumps(meta, ensure_ascii=False, indent=2), quote=False)}</pre></details>'
            f"</figure>"
        )
    warn_html = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
    title = html.escape(run.get("title") or "参数矩阵对比")
    prompt = html.escape(run.get("prompt") or "")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} · 参数矩阵对比</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; font-family: -apple-system, "Microsoft YaHei", "PingFang SC", sans-serif; background: #14161a; color: #e7e9ee; }}
  header {{ padding: 18px 22px 10px; border-bottom: 1px solid #2a2f38; }}
  h1 {{ font-size: 19px; margin: 0 0 6px; }}
  .sub {{ font-size: 12.5px; color: #9aa4b2; line-height: 1.7; }}
  .bar {{ display: flex; flex-wrap: wrap; gap: 10px; padding: 12px 22px; position: sticky; top: 0; background: #14161af2; backdrop-filter: blur(6px); border-bottom: 1px solid #2a2f38; z-index: 5; }}
  .f {{ font-size: 13px; color: #cfd6e2; display: flex; gap: 6px; align-items: center; }}
  select {{ background: #1c2027; color: #e7e9ee; border: 1px solid #333a45; border-radius: 7px; padding: 5px 8px; font-size: 13px; }}
  .count {{ margin-left: auto; font-size: 13px; color: #9aa4b2; }}
  main {{ padding: 16px 22px 40px; display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 14px; }}
  .cell {{ margin: 0; background: #1b1f26; border: 1px solid #2a2f38; border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
  .cell img {{ width: 100%; display: block; cursor: zoom-in; background: #0d0f12; }}
  figcaption {{ padding: 8px 10px 4px; font-size: 12.5px; line-height: 1.55; }}
  .hint {{ color: #8b94a3; font-size: 12px; margin-top: 2px; }}
  details {{ padding: 0 10px 10px; }}
  summary {{ cursor: pointer; font-size: 12px; color: #8fb6ff; }}
  pre {{ white-space: pre-wrap; word-break: break-all; font-size: 11.5px; color: #a9b4c4; background: #12151a; border-radius: 8px; padding: 8px; max-height: 260px; overflow: auto; }}
  #zoom {{ position: fixed; inset: 0; background: #000000ee; display: none; align-items: center; justify-content: center; z-index: 50; padding: 30px; }}
  #zoom.on {{ display: flex; }}
  #zoom img {{ max-width: 96vw; max-height: 92vh; object-fit: contain; }}
  #zoom .cap {{ position: absolute; bottom: 12px; left: 0; right: 0; text-align: center; font-size: 13px; color: #cfd6e2; }}
  .empty {{ color: #9aa4b2; padding: 20px 22px; }}
  ul.warn {{ margin: 6px 0 0 18px; color: #ffb457; font-size: 12.5px; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="sub">参数矩阵：{html.escape(axis_desc) or "（未记录）"}<br />
  共 {len(shown)} 格有图 / {len(cells)} 格；图片已内嵌（{total_bytes / 1048576:.1f} MB），<b>本文件不依赖任何网络或本地资源，可离线双击打开</b>。<br />
  真实任务记录，未估算。生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}</div>
  {f'<ul class="warn">{warn_html}</ul>' if warnings else ''}
</header>
<div class="bar">
  {''.join(filters) or '<span class="sub">（只有一个组合，无需筛选）</span>'}
  <span class="count" id="count">显示 {len(shown)} / {len(shown)}</span>
</div>
<main id="grid">
  {''.join(cards) if cards else '<div class="empty">还没有可展示的图片</div>'}
</main>
<div id="zoom"><img id="zoomImg" alt="放大预览" /><div class="cap" id="zoomCap"></div></div>
{f'<p class="empty">原提示词：{prompt}</p>' if prompt else ''}
<script>
(function () {{
  var cells = Array.prototype.slice.call(document.querySelectorAll(".cell"));
  var selects = Array.prototype.slice.call(document.querySelectorAll("select[data-dim]"));
  var countEl = document.getElementById("count");
  function apply() {{
    var shown = 0;
    cells.forEach(function (el) {{
      var ok = selects.every(function (s) {{
        var v = s.value;
        if (!v) return true;
        return (el.getAttribute("data-" + s.getAttribute("data-dim")) || "") === v;
      }});
      el.style.display = ok ? "" : "none";
      if (ok) shown++;
    }});
    if (countEl) countEl.textContent = "显示 " + shown + " / " + cells.length;
  }}
  selects.forEach(function (s) {{ s.addEventListener("change", apply); }});
  var zoom = document.getElementById("zoom");
  var zoomImg = document.getElementById("zoomImg");
  var zoomCap = document.getElementById("zoomCap");
  cells.forEach(function (el) {{
    var img = el.querySelector("img");
    if (!img) return;
    img.addEventListener("click", function () {{
      zoomImg.src = img.src;
      var cap = el.querySelector("figcaption");
      zoomCap.textContent = cap ? cap.textContent : "";
      zoom.classList.add("on");
    }});
  }});
  zoom.addEventListener("click", function () {{ zoom.classList.remove("on"); zoomImg.src = ""; }});
  document.addEventListener("keydown", function (e) {{ if (e.key === "Escape") {{ zoom.classList.remove("on"); zoomImg.src = ""; }} }});
  apply();
}})();
</script>
</body>
</html>
"""
