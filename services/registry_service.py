from __future__ import annotations
import json
import logging
from pathlib import Path

from core.config import settings
from models.kb_skill import KBRegistry, KBSkill

logger = logging.getLogger(__name__)


def load_registry() -> KBRegistry:
    """
    讀取 registry.json。
    本機模擬：讀本機檔案。
    未來：若設定了 registry_url，則從 GitHub 或 Registry API 拉取。
    """
    if settings.registry_url:
        return _load_from_url(settings.registry_url)
    return _load_from_file(settings.registry_path)


def _load_from_file(path: str) -> KBRegistry:
    p = Path(path)
    if not p.exists():
        logger.warning(f"registry.json 不存在：{p.resolve()}，回傳空 registry")
        from datetime import datetime, timezone
        return KBRegistry(updated_at=datetime.now(timezone.utc).isoformat())
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        registry = KBRegistry(**data)
        logger.info(f"Registry 載入：{len(registry.skills)} 個 KB Skill（{p.resolve()}）")
        return registry
    except Exception as e:
        logger.error(f"registry.json 解析失敗：{e}")
        from datetime import datetime, timezone
        return KBRegistry(updated_at=datetime.now(timezone.utc).isoformat())


def _load_from_url(url: str) -> KBRegistry:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            registry = KBRegistry(**data)
            logger.info(f"Registry 從 URL 載入：{len(registry.skills)} 個 KB Skill")
            return registry
    except Exception as e:
        logger.error(f"Registry URL 讀取失敗：{e}，回傳空 registry")
        from datetime import datetime, timezone
        return KBRegistry(updated_at=datetime.now(timezone.utc).isoformat())


def get_all_skills() -> list[KBSkill]:
    return load_registry().skills
