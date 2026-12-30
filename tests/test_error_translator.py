from app import error_translator as et


def test_oom_detection():
    assert et.is_oom_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert et.is_oom_text("CUDA error: out of memory")
    assert not et.is_oom_text("everything is fine")


def test_translate_oom():
    hits = et.translate_text("RuntimeError: CUDA out of memory.")
    assert hits and hits[0].is_oom
    assert "显存" in hits[0].title
    assert hits[0].suggestion


def test_translate_common_errors():
    assert "端口" in et.translate_text("OSError: [WinError 10048] Address already in use")[0].title
    assert "依赖" in et.translate_text("ModuleNotFoundError: No module named 'cv2'")[0].title
    assert "端口" not in et.translate_text("").__repr__()
    assert et.translate_text("") == []
    t = et.translate_text("some random log line")
    assert t == []


def test_translate_line_and_summary():
    line = "RuntimeError: CUDA out of memory. Tried to allocate 512 MiB"
    tr = et.translate_line(line)
    assert tr and tr["is_oom"] and "original" in tr
    s = et.summarize("Address already in use\nCUDA out of memory")
    assert s["is_oom"] is True
    assert et.translate_line("normal line") is None
    assert et.summarize("normal") is None


def test_truncated_model_translation():
    tr = et.translate_text("Error while deserializing header: HeaderTooLarge / unexpected end of file")
    assert tr and "损坏" in tr[0].title
