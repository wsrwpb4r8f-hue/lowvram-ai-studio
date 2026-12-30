import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = Config(config_path=tmp_path / "config.local.json", work_root=str(tmp_path / "work"))
    c.set("paths.output_dir", str(tmp_path / "成品"))
    c.set("paths.models_root", str(tmp_path / "work" / "models"))
    c.set("paths.cache_root", str(tmp_path / "work" / "缓存"))
    c.set("paths.temp_dir", str(tmp_path / "work" / "临时"))
    c.set("paths.backup_dir", str(tmp_path / "work" / "备份"))
    c.set("paths.data_dir", str(tmp_path / "work" / "数据"))
    c.save()
    return c
