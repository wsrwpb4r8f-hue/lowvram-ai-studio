import json
import os

import pytest

from app.config import Config, _strip_masked_secrets, deep_merge
from app.security import (
    SessionTokens,
    check_password_strength,
    generate_strong_password,
    hash_password,
    mask_secret,
    redact_obj,
    redact_text,
    verify_password,
)


def test_config_defaults_and_public_masking(cfg):
    cfg.set("network.civitai_api_key", "civ-secret-1234567890")
    cfg.set("network.hf_token", "test-hf-token-abcdef")
    cfg.save()
    pub = cfg.public_dict()
    assert "1234567890" not in json.dumps(pub)
    assert pub["network"]["civitai_api_key"].startswith("civ")
    assert pub["network"]["civitai_api_key_set"] is True
    assert pub["network"]["hf_token_set"] is True
    assert "civ-secret" not in json.dumps(pub)


def test_masked_secret_not_overwrite():
    patch = {"network": {"civitai_api_key": "civ***90", "hf_token": "hf_***yz", "hf_mirror": "https://x"}}
    clean = _strip_masked_secrets(patch)
    assert "civitai_api_key" not in clean["network"]
    assert "hf_token" not in clean["network"]
    assert clean["network"]["hf_mirror"] == "https://x"


def test_config_update_keeps_real_secret(cfg):
    cfg.set("network.civitai_api_key", "real-secret-key-999")
    cfg.update({"network": {"civitai_api_key": "real***99"}})
    assert cfg.get("network.civitai_api_key") == "real-secret-key-999"


def test_subprocess_env_redirects_caches(cfg, tmp_path):
    env = cfg.subprocess_env(base={"PATH": "/usr/bin"})
    for key in ("HF_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "GRADIO_TEMP_DIR", "TEMP", "TMP", "npm_config_cache"):
        assert key in env
        assert str(tmp_path) in env[key]
    assert env["UV_LINK_MODE"] == "copy"
    assert env["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert env["PATH"] == "/usr/bin"


def test_hf_endpoint_switch(cfg):
    assert cfg.hf_endpoint == "https://hf-mirror.com"
    cfg.set("network.use_hf_mirror", False)
    assert cfg.hf_endpoint == "https://huggingface.co"


def test_deep_merge():
    a = {"x": {"a": 1, "b": 2}, "y": 1}
    b = {"x": {"b": 3}, "z": 9}
    m = deep_merge(a, b)
    assert m == {"x": {"a": 1, "b": 3}, "y": 1, "z": 9}
    assert a["x"]["b"] == 2


def test_mask_and_redact():
    assert mask_secret("") == ""
    assert mask_secret("abc") == "***"
    assert mask_secret("abcdefghij") == "abc***ij"
    text = "token=supersecret123 and hf_ABCDEFGHIJKLMNOPQRSTUV"
    red = redact_text(text, ["supersecret123"])
    assert "supersecret123" not in red
    assert "hf_ABCDEFGHIJKLMNOPQRSTUV" not in red
    obj = redact_obj({"api_key": "zzz", "msg": "hello supersecret123"}, ["supersecret123"])
    assert obj["api_key"] == "***已隐藏***"
    assert "supersecret123" not in obj["msg"]


def test_password_hashing_and_strength():
    h, salt = hash_password("Abcdef12345")
    assert verify_password("Abcdef12345", h, salt)
    assert not verify_password("wrong", h, salt)
    assert check_password_strength("short")[0] is False
    assert check_password_strength("abcdefghij")[0] is False  # 无数字
    assert check_password_strength("abcdefgh12")[0] is True
    assert check_password_strength("a1b2c3d4e5f6g7h8i9")[0] is True
    pwd = generate_strong_password()
    assert check_password_strength(pwd)[0]


def test_session_tokens():
    now = [1000.0]
    tm = SessionTokens(ttl_seconds=10, clock=lambda: now[0])
    tok = tm.issue()
    assert tm.valid(tok)
    now[0] += 11
    assert not tm.valid(tok)
    tok2 = tm.issue()
    tm.revoke(tok2)
    assert not tm.valid(tok2)
    assert not tm.valid(None)
