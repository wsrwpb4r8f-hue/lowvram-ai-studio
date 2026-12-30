"""手机遥控（局域网）：默认关闭、强密码鉴权、仅局域网、不做任何公网映射/内网穿透。"""
from __future__ import annotations

import socket
from typing import Any

from .security import SessionTokens, check_password_strength, generate_strong_password, hash_password, verify_password


def get_lan_ip() -> str:
    """取本机局域网 IP（不真的发包）。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        finally:
            s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        return ip or "127.0.0.1"
    except Exception:
        return "127.0.0.1"


def is_loopback_host(host: str | None) -> bool:
    h = (host or "").strip()
    return h in ("127.0.0.1", "::1", "localhost", "testclient")


def make_qr_svg(text: str) -> str:
    """生成扫码用 QR 的 SVG 字符串；qrcode 库缺失时返回空字符串。"""
    try:
        import qrcode  # type: ignore
        import qrcode.image.svg as svg  # type: ignore

        img = qrcode.make(text, image_factory=svg.SvgPathImage, box_size=8, border=2)
        import io

        buf = io.BytesIO()
        img.save(buf)
        return buf.getvalue().decode("utf-8")
    except Exception:
        return ""


class LanRemote:
    """管理手机遥控开关与鉴权。"""

    def __init__(self, config, tokens: SessionTokens | None = None, ip_getter=get_lan_ip):
        self.config = config
        self.tokens = tokens or SessionTokens(ttl_seconds=12 * 3600)
        self.ip_getter = ip_getter

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("lan.enabled", False)) and bool(self.config.get("lan.password_hash"))

    @property
    def port(self) -> int:
        return int(self.config.get("lan.port", 8765))

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "port": self.port,
            "url": f"http://{self.ip_getter()}:{self.port}/" if self.enabled else "",
            "password_set": bool(self.config.get("lan.password_hash")),
            "note": "仅限同一 Wi-Fi 下的手机访问；不做公网映射/内网穿透。默认关闭。",
        }

    def enable(self, custom_password: str | None = None) -> dict:
        """开启手机遥控：返回一次性明文密码（仅本次显示，之后只存哈希）。"""
        password = (custom_password or "").strip()
        if password:
            ok, msg = check_password_strength(password)
            if not ok:
                raise ValueError(f"密码不够强：{msg}")
        else:
            password = generate_strong_password(14)
        h, salt = hash_password(password)
        self.config.set("lan.enabled", True)
        self.config.set("lan.password_hash", h)
        self.config.set("lan.password_salt", salt)
        self.config.save()
        self.tokens.revoke_all()
        url = f"http://{self.ip_getter()}:{self.port}/"
        return {
            "enabled": True,
            "url": url,
            "password": password,
            "password_note": "请立刻保存这个密码，关闭后不再显示明文",
            "qr_svg": make_qr_svg(url),
            "note": "只在同一局域网内可访问；不做公网映射。刚开启/关闭时请重启一次工作台，监听地址（仅本机 ⇄ 局域网）才会切换。",
        }

    def disable(self) -> dict:
        self.config.set("lan.enabled", False)
        self.config.set("lan.password_hash", "")
        self.config.set("lan.password_salt", "")
        self.config.save()
        self.tokens.revoke_all()
        return self.status()

    def login(self, password: str) -> dict:
        if not self.enabled:
            raise ValueError("手机遥控未开启")
        if not verify_password(password or "", self.config.get("lan.password_hash", ""), self.config.get("lan.password_salt", "")):
            raise ValueError("密码错误")
        token = self.tokens.issue()
        return {"token": token, "expires_in": self.tokens.ttl}

    def is_authorized(self, client_host: str | None, token: str | None) -> bool:
        """本机（127.0.0.1）免鉴权；局域网设备必须带有效令牌。未开启手机遥控时拒绝一切非本机访问。"""
        if is_loopback_host(client_host):
            return True
        if not self.enabled:
            return False
        return self.tokens.valid(token)
