from __future__ import annotations
from typing import Optional
from pydantic import BaseModel


class ConceptScore(BaseModel):
    name: str
    score: float


class KBSkill(BaseModel):
    instance_id: str
    kb_id: str
    name: str
    description: str = ""
    language: str = "zh-TW"
    last_sync: str

    is_local: bool = True
    db_name: Optional[str] = None
    aura_uri: Optional[str] = None
    read_token: Optional[str] = None

    tags: list[str] = []
    top_concepts: list[ConceptScore] = []
    fingerprint_vector: list[float] = []    # 所有 concept 向量的平均，供 embedding 路由

    entity_count: int = 0
    relation_count: int = 0
    document_count: int = 0


class KBRegistry(BaseModel):
    version: str = "1.0"
    updated_at: str
    skills: list[KBSkill] = []
