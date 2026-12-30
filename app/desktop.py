"""桌面窗口壳：pywebview 优先，缺少 pywebview 时回退到系统默认浏览器。

关闭窗口时优雅回收工作台自己拉起的子进程（不误杀用户外部进程）。
"""
from __future__ import annotations

import socket
import sys
import threading
import time
import webbrowser

from .config import Config
from .server import AppContext, create_app


def _free_port(preferred: int) -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", preferred))
        return preferred
    except OSError:
        s.close()
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s2.bind(("127.0.0.1", 0))
        port = s2.getsockname()[1]
        s2.close()
        return port
    finally:
        try:
            s.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    config = Config()
    ctx = AppContext(config)
    app = create_app(ctx=ctx)
    port = _free_port(int(config.get("lan.port", 8765)))
    # 手机遥控仅在同一局域网：开启时监听 0.0.0.0，否则只听 127.0.0.1
    host = "0.0.0.0" if config.get("lan.enabled", False) else "127.0.0.1"
    url = f"http://127.0.0.1:{port}/"

    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    # 等端口就绪
    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)

    try:
        import webview  # type: ignore

        window = webview.create_window("低显存 AI 工作台", url, width=1380, height=920, min_size=(1024, 700), text_select=True)
        webview.start(debug="--debug" in argv)
    except Exception:
        # 回退：系统浏览器
        webbrowser.open(url)
        print(f"已在浏览器打开：{url}\n关闭本窗口（或按 Ctrl+C）即退出并回收工作台启动的子进程。")
        try:
            while t.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        server.should_exit = True
        try:
            import asyncio

            asyncio.run(ctx.shutdown())
        except Exception:
            pass
        t.join(timeout=5)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
