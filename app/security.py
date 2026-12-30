"""密钥脱敏、日志脱敏、密码哈希、会话令牌。"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from typing import Iterable

MASK = "***已隐藏***"

_TOKEN_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)(api[_-]?key|token|password|secret)\s*[=:]\s*[\"']?[^\s\"']{6,}"),
]


def mask_secret(value: str | None) -> str:
    if not value:
        return ""
    s = str(value)
    if len(s) <= 6:
        return "***"
    return f"{s[:3]}***{s[-2:]}"


def redact_text(text: str, secrets_list: Iterable[str] | None = None) -> str:
    """把日志/报错里的密钥替换掉。空密钥、太短的字符串跳过。"""
    if not text:
        return text
    out = str(text)
    for s in secrets_list or []:
        if s and len(str(s)) >= 6:
            out = out.replace(str(s), MASK)
    for pat in _TOKEN_PATTERNS:
        out = pat.sub(lambda m: MASK if len(m.group(0)) > 8 else m.group(0), out)
    return out


def redact_obj(obj, secrets_list: Iterable[str] | None = None):
    if isinstance(obj, str):
        return redact_text(obj, secrets_list)
    if isinstance(obj, dict):
        return {
            k: (MASK if k.lower() in ("api_key", "token", "password", "civitai_api_key", "hf_token") and obj[k] else redact_obj(v, secrets_list))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [redact_obj(x, secrets_list) for x in obj]
    return obj


# ---------------- 密码 ----------------
def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex(), salt


def verify_password(password: str, expected_hash: str, salt: str) -> bool:
    if not expected_hash or not salt:
        return False
    got, _ = hash_password(password, salt)
    return hmac.compare_digest(got, expected_hash)


def check_password_strength(password: str) -> tuple[bool, str]:
    """强密码要求：至少 10 位，包含字母和数字（或足够长的随机串）。"""
    if not password:
        return False, "密码不能为空"
    if len(password) < 10:
        return False, "密码至少 10 位"
    if len(password) >= 16:
        return True, "强度足够"
    has_letter = any(c.isalpha() for c in password)
    has_digit = any(c.isdigit() for c in password)
    if has_letter and has_digit:
        return True, "强度足够"
    return False, "密码需同时包含字母和数字（或长度 ≥16 位）"


def generate_strong_password(length: int = 14) -> str:
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    while True:
        pwd = "".join(secrets.choice(alphabet) for _ in range(length))
        if check_password_strength(pwd)[0]:
            return pwd


class SessionTokens:
    """内存会话令牌（重启即失效）。"""

    def __init__(self, ttl_seconds: int = 12 * 3600, clock=time.time):
        self.ttl = ttl_seconds
        self.clock = clock
        self._tokens: dict[str, float] = {}

    def issue(self) -> str:
        tok = secrets.token_urlsafe(32)
        self._tokens[tok] = self.clock() + self.ttl
        return tok

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        exp = self._tokens.get(token)
        if exp is None:
            return False
        if exp < self.clock():
            self._tokens.pop(token, None)
            return False
        return True

    def revoke(self, token: str) -> None:
        self._tokens.pop(token, None)

    def revoke_all(self) -> None:
        self._tokens.clear()
