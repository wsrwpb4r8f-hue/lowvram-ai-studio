"""夜间队列：排队、失败跳过、断点续跑、完成报告；跑完关机默认关闭。"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable


class NightQueue:
    def __init__(self, data_dir: Path, run_job: Callable[[dict], Awaitable[dict]] | None = None, shutdown_fn: Callable[[], Any] | None = None, shutdown_enabled: bool = False):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "night_queue.json"
        self.run_job = run_job
        self.shutdown_fn = shutdown_fn
        self.shutdown_enabled = bool(shutdown_enabled)  # 默认关闭！
        self.items: list[dict] = []
        self.running = False
        self.stop_requested = False
        self.current_id: str | None = None
        self.last_report: dict | None = None
        self.load()

    # ---------- 持久化 ----------
    def load(self) -> None:
        if self.path.exists():
            try:
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                    self.items = obj["items"]
            except Exception:
                pass
        # 断点续跑：上次被中断时处于 running 的任务 → 恢复为 pending
        changed = False
        for it in self.items:
            if it.get("status") == "running":
                it["status"] = "pending"
                it["note"] = "上次运行被中断，已恢复为待运行（断点续跑）"
                changed = True
        if changed:
            self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"items": self.items}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ---------- 队列操作 ----------
    def add(self, job: dict) -> dict:
        item = {
            "id": uuid.uuid4().hex[:10],
            "kind": job.get("kind", "image"),
            "payload": {k: v for k, v in job.items() if k not in ("id", "status")},
            "status": "pending",
            "attempts": 0,
            "output": None,
            "error": "",
            "added_at": time.time(),
            "finished_at": None,
            "note": "",
        }
        self.items.append(item)
        self.save()
        return item

    def list(self) -> list[dict]:
        return list(self.items)

    def cancel_pending(self) -> int:
        n = 0
        for it in self.items:
            if it.get("status") == "pending":
                it["status"] = "cancelled"
                n += 1
        self.save()
        return n

    def clear_finished(self) -> int:
        before = len(self.items)
        self.items = [it for it in self.items if it.get("status") in ("pending", "running")]
        self.save()
        return before - len(self.items)

    def stop(self) -> None:
        self.stop_requested = True

    def pending_count(self) -> int:
        return sum(1 for it in self.items if it.get("status") == "pending")

    # ---------- 运行 ----------
    async def process_all(self, on_progress: Callable[[dict], Any] | None = None) -> dict:
        """按顺序跑完所有 pending；失败跳过继续；全部结束生成完成报告。"""
        if self.running:
            raise RuntimeError("队列正在运行中")
        if self.run_job is None:
            raise RuntimeError("没有配置任务执行器")
        self.running = True
        self.stop_requested = False
        started = time.time()
        processed = 0
        try:
            # 再次检查断点：running 残留恢复 pending
            for it in self.items:
                if it.get("status") == "running":
                    it["status"] = "pending"
            while not self.stop_requested:
                nxt = next((it for it in self.items if it.get("status") == "pending"), None)
                if nxt is None:
                    break
                self.current_id = nxt["id"]
                nxt["status"] = "running"
                nxt["attempts"] = int(nxt.get("attempts") or 0) + 1
                nxt["started_at"] = time.time()
                self.save()
                try:
                    res = self.run_job({**nxt.get("payload", {}), "queue_item_id": nxt["id"]})
                    if inspect.isawaitable(res):
                        res = await res
                    if isinstance(res, dict) and res.get("status") == "cancelled":
                        nxt["status"] = "cancelled"
                        nxt["note"] = "任务被取消"
                    else:
                        nxt["status"] = "done"
                        nxt["output"] = (res or {}).get("items") if isinstance(res, dict) else res
                        nxt["result"] = res if isinstance(res, dict) else {"value": res}
                except Exception as exc:
                    # 失败跳过（不阻塞后续任务）
                    nxt["status"] = "failed"
                    nxt["error"] = str(exc)
                    nxt["note"] = "失败已跳过，继续下一个"
                nxt["finished_at"] = time.time()
                processed += 1
                self.save()
                if on_progress:
                    try:
                        r = on_progress({"item": nxt, "processed": processed, "pending": self.pending_count()})
                        if inspect.isawaitable(r):
                            await r
                    except Exception:
                        pass
            # 被停止时：当前项回滚为 pending 以便下次断点续跑
            if self.current_id and self.stop_requested:
                for it in self.items:
                    if it["id"] == self.current_id and it.get("status") == "running":
                        it["status"] = "pending"
                        it["note"] = "已手动停止，下次从这项继续"
            self.save()
            report = self._build_report(time.time() - started)
            self.last_report = report
            shutil_done = False
            if self.shutdown_enabled and not self.stop_requested and processed > 0 and self.shutdown_fn is not None:
                try:
                    r = self.shutdown_fn()
                    if inspect.isawaitable(r):
                        await r
                    shutil_done = True
                except Exception:
                    shutil_done = False
            report["shutdown_triggered"] = shutil_done
            return report
        finally:
            self.running = False
            self.current_id = None
            self.save()

    def _build_report(self, elapsed_s: float) -> dict:
        done = [it for it in self.items if it.get("status") == "done"]
        failed = [it for it in self.items if it.get("status") == "failed"]
        pending = [it for it in self.items if it.get("status") == "pending"]
        report = {
            "generated_at": time.time(),
            "elapsed_s": round(elapsed_s, 1),
            "done": len(done),
            "failed": len(failed),
            "pending_left": len(pending),
            "shutdown_when_done": self.shutdown_enabled,
            "shutdown_triggered": False,
            "failed_items": [{"id": it["id"], "error": it.get("error", ""), "payload_prompt": (it.get("payload") or {}).get("prompt", "")[:80]} for it in failed],
            "done_items": [{"id": it["id"], "output": it.get("output")} for it in done],
        }
        lines = [
            "夜间队列完成报告",
            f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"总耗时：{report['elapsed_s']} 秒",
            f"成功：{len(done)}　失败（已跳过）：{len(failed)}　剩余待运行：{len(pending)}",
        ]
        for f in report["failed_items"]:
            lines.append(f"  ✗ {f['id']}（{f.get('payload_prompt', '')}）：{f['error']}")
        report["text"] = "\n".join(lines)
        rp = self.data_dir / f"night_queue_report_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        try:
            rp.write_text(report["text"], encoding="utf-8")
            report["report_path"] = str(rp)
        except Exception:
            report["report_path"] = ""
        return report
