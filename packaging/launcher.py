"""PyInstaller 入口（v3.0.0，稳定路径；未在 Windows runner 实测）。

要点：
- 程序化 `uvicorn.run(app)`（不要用 `uvicorn 模块:app` 字符串，冻结后会导入失败）；
- 单 worker（多 worker 在冻结环境会因重新导入模块而崩）；
- 只监听 127.0.0.1（手机遥控开启时才 0.0.0.0，仍限局域网）。
"""
from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from app import desktop

    try:
        return int(desktop.main(sys.argv[1:]) or 0)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
