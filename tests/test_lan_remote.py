import pytest

from app.lan_remote import LanRemote, get_lan_ip, is_loopback_host, make_qr_svg
from app.security import check_password_strength


def make_lan(cfg):
    return LanRemote(cfg, ip_getter=lambda: "192.168.1.50")


def test_default_off_and_loopback_only(cfg):
    lan = make_lan(cfg)
    assert lan.enabled is False
    st = lan.status()
    assert st["enabled"] is False and st["url"] == ""
    # 本机永远允许
    assert lan.is_authorized("127.0.0.1", None) is True
    assert lan.is_authorized("::1", None) is True
    assert lan.is_authorized("localhost", None) is True
    assert lan.is_authorized("testclient", None) is True
    # 关闭状态：局域网一律拒绝
    assert lan.is_authorized("192.168.1.20", None) is False
    assert lan.is_authorized("192.168.1.20", "any-token") is False
    with pytest.raises(ValueError):
        lan.login("whatever")


def test_enable_generates_strong_password_and_auth(cfg):
    lan = make_lan(cfg)
    res = lan.enable()
    assert res["enabled"] is True
    assert res["url"] == "http://192.168.1.50:8765/"
    assert check_password_strength(res["password"])[0]
    assert res["qr_svg"] == "" or "<svg" in res["qr_svg"]
    assert lan.enabled is True
    # 密码只存哈希
    assert res["password"] not in str(cfg.data)
    # 未登录的局域网请求被拒
    assert lan.is_authorized("192.168.1.20", None) is False
    assert lan.is_authorized("192.168.1.20", "wrong-token") is False
    # 错误密码
    with pytest.raises(ValueError):
        lan.login("wrong-password-1")
    # 正确密码 → 发令牌
    tok = lan.login(res["password"])["token"]
    assert lan.is_authorized("192.168.1.20", tok) is True
    assert lan.is_authorized("192.168.1.21", "other") is False


def test_custom_password_strength_check(cfg):
    lan = make_lan(cfg)
    with pytest.raises(ValueError) as exc:
        lan.enable("123456")
    assert "密码不够强" in str(exc.value)
    assert lan.enabled is False
    res = lan.enable("MyStrongPass2026")
    assert res["password"] == "MyStrongPass2026"
    tok = lan.login("MyStrongPass2026")["token"]
    assert lan.is_authorized("10.0.0.5", tok)


def test_disable_revokes_tokens(cfg):
    lan = make_lan(cfg)
    res = lan.enable()
    tok = lan.login(res["password"])["token"]
    assert lan.is_authorized("192.168.1.20", tok)
    st = lan.disable()
    assert st["enabled"] is False
    assert lan.is_authorized("192.168.1.20", tok) is False
    assert cfg.get("lan.password_hash") == ""


def test_helpers():
    assert is_loopback_host("127.0.0.1") and is_loopback_host("::1") and not is_loopback_host("192.168.1.2")
    ip = get_lan_ip()
    assert isinstance(ip, str) and len(ip) > 0
    svg = make_qr_svg("http://192.168.1.50:8765/")
    assert svg == "" or ("svg" in svg)
