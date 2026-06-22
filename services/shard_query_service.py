from __future__ import annotations
import asyncio
import logging
from uuid import UUID

from neo4j import AsyncGraphDatabase, AsyncDriver

from core.config import settings
from models.kb_skill import KBSkill

logger = logging.getLogger(__name__)

_ALL_REL = (
    "IS_A|PART_OF|CONTAINS|INSTANCE_OF|CAUSES|PREVENTS|ENABLES|IMPROVES|INHIBITS|"
    "USES|REQUIRES|PRODUCES|IMPLEMENTS|REPLACES|EXTENDS|CONTRASTS|SIMILAR_TO|OUTPERFORMS|"
    "DEFINED_AS|HAS_PROPERTY|MEASURED_BY|APPLIES_TO|PRECEDES|FOLLOWS|CO_OCCURS|"
    "INPUTS|TRANSFORMS|CREATED_BY|SOLVES|RELATED_TO"
)

# 本機共用 driver（指向同一台 Neo4j）
_local_driver: AsyncDriver | None = None


def get_local_driver() -> AsyncDriver:
    global _local_driver
    if _local_driver is None:
        _local_driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _local_driver


async def close_local_driver() -> None:
    global _local_driver
    if _local_driver:
        await _local_driver.close()
        _local_driver = None


# ── 單一 Shard 查詢 ───────────────────────────────────────────────────────────

async def query_shard(
    skill: KBSkill,
    terms: list[str],
    hops: int = 1,
    limit: int = 50,
) -> tuple[list[str], list[str]]:
    """
    查詢單一 KB Shard，回傳 (facts, doc_ids)。
    本機模式：連本機 Neo4j 的 db_name 資料庫。
    遠端模式（Phase 2b）：連 AuraDB。
    """
    try:
        async with asyncio.timeout(settings.shard_timeout_seconds):
            if skill.is_local:
                return await _query_local(skill, terms, hops, limit)
            else:
                return await _query_auradb(skill, terms, hops, limit)
    except TimeoutError:
        logger.warning(f"Shard 查詢逾時：{skill.name}（{skill.instance_id}）")
        return [], []
    except Exception as e:
        logger.warning(f"Shard 查詢失敗 [{skill.name}]：{e}")
        return [], []


async def _query_local(
    skill: KBSkill,
    terms: list[str],
    hops: int,
    limit: int,
) -> tuple[list[str], list[str]]:
    driver = get_local_driver()
    db = skill.db_name or None
    terms_lower = [t.lower() for t in terms]

    # 1-hop SVO 事實查詢（WITH DISTINCT 保留 confidence 排序）
    cypher = f"""
    MATCH (s:Entity)-[r:{_ALL_REL}]->(o:Entity)
    WHERE toLower(s.name) IN $terms OR toLower(o.name) IN $terms
    WITH s.name AS subj, type(r) AS rel_type, r.verb AS verb,
         o.name AS obj, r.source_doc_id AS doc_id,
         coalesce(r.confidence, 0.0) AS conf
    ORDER BY conf DESC
    RETURN DISTINCT subj, rel_type, verb, obj, doc_id
    LIMIT $lim
    """
    if hops >= 2:
        cypher = f"""
        MATCH (seed:Entity)-[r1:{_ALL_REL}]->(mid:Entity)-[r2:{_ALL_REL}]->(leaf:Entity)
        WHERE toLower(seed.name) IN $terms
        WITH seed.name AS subj, type(r1) AS rel_type, r1.verb AS verb,
             mid.name AS obj, r1.source_doc_id AS doc_id
        RETURN DISTINCT subj, rel_type, verb, obj, doc_id
        UNION
        MATCH (s:Entity)-[r:{_ALL_REL}]->(o:Entity)
        WHERE toLower(s.name) IN $terms OR toLower(o.name) IN $terms
        WITH s.name AS subj, type(r) AS rel_type, r.verb AS verb,
             o.name AS obj, r.source_doc_id AS doc_id
        RETURN DISTINCT subj, rel_type, verb, obj, doc_id
        LIMIT $lim
        """

    kwargs = {"terms": terms_lower, "lim": limit}
    result = await driver.execute_query(
        cypher, **kwargs, **({"database_": db} if db else {})
    )

    seen: set[str] = set()
    facts: list[str] = []
    doc_ids: set[str] = set()
    for rec in result.records:
        verb = rec["verb"] or rec["rel_type"]
        fact = f"[{rec['rel_type']}] {rec['subj']} {verb} {rec['obj']}"
        if fact not in seen:
            seen.add(fact)
            facts.append(fact)
        if rec["doc_id"]:
            doc_ids.add(str(rec["doc_id"]))

    return facts, list(doc_ids)


async def _query_auradb(
    skill: KBSkill,
    terms: list[str],
    hops: int,
    limit: int,
) -> tuple[list[str], list[str]]:
    """Phase 2b：連接真實 AuraDB（目前為 placeholder）。"""
    if not skill.aura_uri or not skill.read_token:
        logger.warning(f"Shard {skill.name} 缺少 aura_uri 或 read_token")
        return [], []

    driver = AsyncGraphDatabase.driver(
        skill.aura_uri,
        auth=("neo4j", skill.read_token),
    )
    try:
        return await _query_local_with_driver(driver, None, terms, hops, limit)
    finally:
        await driver.close()


async def _query_local_with_driver(
    driver: AsyncDriver,
    db: str | None,
    terms: list[str],
    hops: int,
    limit: int,
) -> tuple[list[str], list[str]]:
    terms_lower = [t.lower() for t in terms]
    cypher = f"""
    MATCH (s:Entity)-[r:{_ALL_REL}]->(o:Entity)
    WHERE toLower(s.name) IN $terms OR toLower(o.name) IN $terms
    WITH s.name AS subj, type(r) AS rel_type, r.verb AS verb,
         o.name AS obj, r.source_doc_id AS doc_id,
         coalesce(r.confidence, 0.0) AS conf
    ORDER BY conf DESC
    RETURN DISTINCT subj, rel_type, verb, obj, doc_id
    LIMIT $lim
    """
    result = await driver.execute_query(
        cypher, terms=terms_lower, lim=limit,
        **({"database_": db} if db else {})
    )
    seen: set[str] = set()
    facts, doc_ids = [], set()
    for rec in result.records:
        verb = rec["verb"] or rec["rel_type"]
        fact = f"[{rec['rel_type']}] {rec['subj']} {verb} {rec['obj']}"
        if fact not in seen:
            seen.add(fact)
            facts.append(fact)
        if rec["doc_id"]:
            doc_ids.add(str(rec["doc_id"]))
    return facts, list(doc_ids)


# ── 取得文件內容（從主資料庫）────────────────────────────────────────────────

async def get_doc_content(doc_id: str, max_chars: int = 1500) -> dict | None:
    """
    取得文件內容。優先查 Document 節點；若不存在，嘗試以 doc_id 當作 Entity
    名稱查 description 欄位作為替代文本（KB 尚無 Document 節點時的 fallback）。
    """
    driver = get_local_driver()
    result = await driver.execute_query(
        "MATCH (d:Document {id: $id}) RETURN d.title AS title, d.content AS content",
        id=doc_id,
    )
    if result.records:
        rec = result.records[0]
        return {
            "title": rec["title"] or "",
            "content": (rec["content"] or "")[:max_chars],
        }

    # Fallback：以 doc_id 當 Entity 名稱，取 description 屬性
    fb = await driver.execute_query(
        "MATCH (e:Entity {name: $name}) WHERE e.description IS NOT NULL "
        "RETURN e.name AS title, e.description AS content LIMIT 1",
        name=doc_id,
    )
    if fb.records:
        rec = fb.records[0]
        return {
            "title": rec["title"] or doc_id,
            "content": (rec["content"] or "")[:max_chars],
        }
    return None


async def get_entity_descriptions(
    skill: KBSkill,
    terms: list[str],
    max_results: int = 5,
    max_chars: int = 500,
) -> list[dict]:
    """
    從 shard 查詢命中 term 的 Entity description，補充給 LLM 當文件背景。
    Document 節點為空時的替代上下文。
    """
    driver = get_local_driver()
    db = skill.db_name or None
    terms_lower = [t.lower() for t in terms]
    try:
        result = await driver.execute_query(
            "MATCH (e:Entity) "
            "WHERE toLower(e.name) IN $terms AND e.description IS NOT NULL "
            "RETURN e.name AS title, e.description AS content "
            "LIMIT $lim",
            terms=terms_lower, lim=max_results,
            **({"database_": db} if db else {}),
        )
        return [
            {
                "title": rec["title"],
                "content": (rec["content"] or "")[:max_chars],
            }
            for rec in result.records
        ]
    except Exception as e:
        logger.warning(f"Entity description 查詢失敗 [{skill.name}]：{e}")
        return []
