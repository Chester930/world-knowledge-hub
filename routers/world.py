"""
World Knowledge Hub — 公共 World Agent 路由

GET  /registry          → 回傳所有已知 KB Skill 描述檔
GET  /stats             → 公開知識統計
POST /chat              → World Agent 問答（SSE）
GET  /explore/entities  → 跨分片實體搜尋
GET  /explore/neighbors → 單 KB 實體鄰居查詢
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from core.config import settings
from services.registry_service import get_all_skills
from services.routing_service import route
from services.shard_query_service import (
    close_local_driver,
    get_doc_content,
    get_entity_descriptions,
    get_local_driver,
    query_shard,
)

router = APIRouter(tags=["world"])
logger = logging.getLogger(__name__)

_ALL_REL = (
    "IS_A|PART_OF|CONTAINS|INSTANCE_OF|CAUSES|PREVENTS|ENABLES|IMPROVES|INHIBITS|"
    "USES|REQUIRES|PRODUCES|IMPLEMENTS|REPLACES|EXTENDS|CONTRASTS|SIMILAR_TO|OUTPERFORMS|"
    "DEFINED_AS|HAS_PROPERTY|MEASURED_BY|APPLIES_TO|PRECEDES|FOLLOWS|CO_OCCURS|"
    "INPUTS|TRANSFORMS|CREATED_BY|SOLVES|RELATED_TO"
)

_llm = None
_concept_cache: dict[str, list[str]] = {}   # insertion-ordered; evicted FIFO when full


def _get_llm():
    global _llm
    if _llm is None:
        p = settings.llm_provider
        if p == "ollama":
            _llm = _OllamaLLM()
        elif p == "openai":
            from openai import OpenAI
            _llm = _OpenAILLM(OpenAI(api_key=settings.openai_api_key))
        elif p == "anthropic":
            import anthropic
            _llm = _AnthropicLLM(anthropic.Anthropic(api_key=settings.anthropic_api_key))
    return _llm


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ── GET /registry ─────────────────────────────────────────────────────────────

@router.get("/registry")
async def get_registry():
    skills = get_all_skills()
    return {
        "count": len(skills),
        "skills": [
            {
                "instance_id": s.instance_id,
                "kb_id": s.kb_id,
                "name": s.name,
                "description": s.description,
                "tags": s.tags,
                "top_concepts": [{"name": c.name, "score": c.score} for c in s.top_concepts[:10]],
                "entity_count": s.entity_count,
                "relation_count": s.relation_count,
                "document_count": s.document_count,
                "last_sync": s.last_sync,
                "is_local": s.is_local,
            }
            for s in skills
        ],
    }


# ── GET /stats ────────────────────────────────────────────────────────────────

@router.get("/stats")
async def get_stats():
    skills = get_all_skills()
    return {
        "kb_count": len(skills),
        "total_entities": sum(s.entity_count for s in skills),
        "total_relations": sum(s.relation_count for s in skills),
        "total_docs": sum(s.document_count for s in skills),
        "instances": list({s.instance_id for s in skills}),
    }


# ── POST /chat ────────────────────────────────────────────────────────────────

@router.post("/chat")
async def world_chat(req: dict):
    question = req.get("question", "").strip()
    top_k = int(req.get("top_k", 3))
    max_chars = int(req.get("max_chars_per_doc", 1500))
    svo_hops = int(req.get("svo_hops", 1))

    async def generate():
        try:
            if not question:
                yield _sse({"error": "請輸入問題"})
                return

            yield _sse({"status": "searching"})

            # ① 讀 registry，路由到最相關的 KB(s)
            skills = get_all_skills()
            if not skills:
                yield _sse({"error": "Registry 為空，請先在智慧知識庫執行 POST /world/sync"})
                return

            routed = route(question, skills)
            if not routed:
                yield _sse({"error": "沒有找到相關的知識庫"})
                return

            kg_route_info = [
                {
                    "kb_id": skill.kb_id,
                    "name": skill.name,
                    "instance_id": skill.instance_id,
                    "score": score,
                    "matched_concepts": matched[:5],
                }
                for skill, score, matched in routed
            ]
            yield _sse({"kg_route": kg_route_info})

            # ② LLM 提取查詢關鍵詞 + 中英文同義詞展開
            terms = await _extract_terms(question)
            if not terms:
                terms = [question[:20]]
            from services.entity_alignment import expand_terms
            terms = expand_terms(terms)
            logger.info(f"展開後 terms：{terms}")

            # ③ 並行查詢各 shard
            shard_tasks = [
                query_shard(skill, terms, hops=svo_hops)
                for skill, _, _ in routed
            ]
            shard_results = await asyncio.gather(*shard_tasks)

            all_facts: list[str] = []
            all_doc_ids: list[str] = []
            seen_facts: set[str] = set()
            seen_docs: set[str] = set()

            for facts, doc_ids in shard_results:
                for f in facts:
                    if f not in seen_facts:
                        seen_facts.add(f)
                        all_facts.append(f)
                for d in doc_ids:
                    if d not in seen_docs:
                        seen_docs.add(d)
                        all_doc_ids.append(d)

            if all_facts:
                yield _sse({"svo_facts": all_facts})

            # ④ 取得文件內容（Document 節點優先，fallback 到 Entity description）
            contexts: list[dict] = []
            sources: list[dict] = []
            for doc_id in all_doc_ids[:top_k]:
                doc = await get_doc_content(doc_id, max_chars)
                if doc:
                    contexts.append(doc)
                    sources.append({"title": doc["title"], "source": "graph"})

            # 若無 Document 節點，補充 Entity descriptions 作為背景上下文
            if not contexts and routed:
                desc_tasks = [
                    get_entity_descriptions(skill, terms, max_results=top_k, max_chars=max_chars)
                    for skill, _, _ in routed
                ]
                desc_batches = await asyncio.gather(*desc_tasks)
                seen_titles: set[str] = set()
                for batch in desc_batches:
                    for d in batch:
                        if d["title"] not in seen_titles:
                            seen_titles.add(d["title"])
                            contexts.append(d)
                            sources.append({"title": d["title"], "source": "entity_desc"})

            yield _sse({"sources": sources})

            if not all_facts and not contexts:
                yield _sse({"error": "公開知識庫中沒有找到相關資訊"})
                return

            # ⑤ LLM 生成回答
            prompt = _build_prompt(question, all_facts, contexts, kg_route_info)
            yield _sse({"status": "generating"})

            async for token in _stream_llm(prompt):
                yield _sse({"token": token})

            yield _sse({"done": True})

        except Exception as e:
            logger.exception("world/chat 發生錯誤")
            yield _sse({"error": str(e)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _extract_terms(question: str) -> list[str]:
    """用 LLM 從問題提取核心概念，同時輸出中文與英文，以匹配多語言 DB entity。"""
    if question in _concept_cache:
        return _concept_cache[question]

    prompt = (
        f"請從以下問題中，提取最多 {settings.concept_extraction_max} 個核心概念或關鍵詞。\n"
        "規則：\n"
        "1. 每個概念只輸出一個詞或短語，每行一個，不加序號或標點\n"
        "2. 若概念有對應英文，同時輸出中文和英文版本（各佔一行）\n"
        "3. 專有名詞（公司名、產品名、人名）保留原文\n\n"
        f"問題：{question}"
    )
    try:
        llm = _get_llm()
        raw = await llm.generate(prompt)
        terms = [line.strip() for line in raw.splitlines() if line.strip()][:settings.concept_extraction_max]
        if len(_concept_cache) >= settings.concept_cache_max:
            _concept_cache.pop(next(iter(_concept_cache)))
        _concept_cache[question] = terms
        logger.info(f"提取概念：{terms}")
        return terms
    except Exception as e:
        logger.warning(f"概念提取失敗，fallback 到空格斷詞：{e}")
        return [w for w in question.split() if len(w) > 1]


def _build_prompt(
    question: str,
    facts: list[str],
    contexts: list[dict],
    routes: list[dict],
) -> str:
    kb_names = "、".join(r["name"] for r in routes)
    parts = [
        f"你是世界知識助手，正在查詢以下公開知識庫：{kb_names}。\n"
        "【重要】無論問題使用何種語言，你的所有回覆必須使用正體（繁體）中文。\n"
    ]
    if facts:
        facts_text = "\n".join(f"• {f}" for f in facts[:40])
        parts.append(f"\n【知識圖譜事實】\n{facts_text}\n")
    if contexts:
        docs = "".join(
            f"\n=== 文件 {i}：{c['title']} ===\n{c['content']}\n"
            for i, c in enumerate(contexts, 1)
        )
        parts.append(f"\n【相關文件】{docs}")
    parts.append(
        f"\n---\n請根據以上公開知識，用繁體中文回答：\n{question}\n\n"
        "回答要求：\n"
        "- 優先引用知識圖譜事實\n"
        "- 若多個知識庫都有資訊，請整合說明\n"
        "- 資訊不足時誠實說明\n"
        "- 回答清晰有條理"
    )
    return "".join(parts)


# ── GET /explore/entities ─────────────────────────────────────────────────────

@router.get("/explore/entities")
async def explore_entities(
    q: str = Query("", description="實體名稱關鍵字"),
    limit: int = Query(30, ge=1, le=100),
):
    skills = get_all_skills()
    if not skills:
        return {"entities": [], "total": 0, "query": q}

    driver = get_local_driver()
    per_shard = max(1, limit // max(len(skills), 1)) * 2

    async def _query_skill(skill):
        try:
            db = skill.db_name if skill.is_local else None
            if q.strip():
                cypher = (
                    "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($q) "
                    "RETURN e.name AS name, e.type AS type, count{(e)-[]->()} AS deg "
                    "ORDER BY deg DESC LIMIT $lim"
                )
                params = {"q": q.strip(), "lim": per_shard}
            else:
                cypher = (
                    "MATCH (e:Entity) WITH e, count{(e)-[]->()} AS deg "
                    "ORDER BY deg DESC LIMIT $lim "
                    "RETURN e.name AS name, e.type AS type, deg"
                )
                params = {"lim": per_shard}

            result = await driver.execute_query(
                cypher, **params, **({"database_": db} if db else {})
            )
            return [
                {
                    "name": r["name"], "type": r["type"] or "Entity",
                    "kb_id": skill.kb_id, "kb_name": skill.name,
                    "instance_id": skill.instance_id, "degree": r["deg"],
                }
                for r in result.records
            ]
        except Exception as e:
            logger.warning(f"實體搜尋失敗 [{skill.name}]：{e}")
            return []

    results_nested = await asyncio.gather(*[_query_skill(s) for s in skills])

    seen: dict[str, dict] = {}
    for batch in results_nested:
        for item in batch:
            key = item["name"].lower()
            if key not in seen or item["degree"] > seen[key]["degree"]:
                seen[key] = item

    merged = sorted(seen.values(), key=lambda x: x["degree"], reverse=True)[:limit]
    return {"entities": merged, "total": len(merged), "query": q}


# ── GET /explore/neighbors ────────────────────────────────────────────────────

@router.get("/explore/neighbors")
async def explore_neighbors(
    entity: str = Query(...),
    kb_id: str = Query(...),
    limit: int = Query(30, ge=1, le=100),
):
    skills = get_all_skills()
    skill = next((s for s in skills if s.kb_id == kb_id), None)
    if not skill:
        return {"nodes": [], "edges": [], "error": "KB 不在 registry 中"}

    driver = get_local_driver()
    db = skill.db_name if skill.is_local else None

    cypher = (
        f"MATCH (e:Entity {{name: $name}})-[r:{_ALL_REL}]-(n:Entity) "
        "RETURN e.name AS src, e.type AS src_type, "
        "type(r) AS rel_type, r.verb AS verb, "
        "n.name AS dst, n.type AS dst_type "
        "LIMIT $lim"
    )
    try:
        result = await driver.execute_query(
            cypher, name=entity, lim=limit, **({"database_": db} if db else {})
        )
    except Exception as e:
        return {"nodes": [], "edges": [], "error": str(e)}

    node_set: dict[str, dict] = {}
    edges: list[dict] = []
    for r in result.records:
        node_set[r["src"]] = {"id": r["src"], "type": r["src_type"] or "Entity", "is_seed": True}
        node_set[r["dst"]] = {"id": r["dst"], "type": r["dst_type"] or "Entity", "is_seed": False}
        edges.append({
            "src": r["src"], "dst": r["dst"],
            "rel_type": r["rel_type"], "verb": r["verb"] or r["rel_type"],
        })

    return {
        "nodes": list(node_set.values()),
        "edges": edges,
        "kb_name": skill.name,
        "instance_id": skill.instance_id,
        "seed_entity": entity,
    }


# ── LLM streaming helpers ─────────────────────────────────────────────────────

async def _stream_llm(prompt: str):
    llm = _get_llm()
    if llm is None:
        yield "（LLM 未設定，請檢查 .env）"
        return
    async for token in llm.stream(prompt):
        yield token


class _OllamaLLM:
    async def generate(self, prompt: str) -> str:
        import aiohttp
        payload = {"model": settings.ollama_llm_model, "prompt": prompt, "stream": False}
        async with aiohttp.ClientSession() as sess:
            async with sess.post(f"{settings.ollama_base_url}/api/generate", json=payload) as resp:
                data = await resp.json()
                return data.get("response", "")

    async def stream(self, prompt: str):
        import aiohttp
        payload = {"model": settings.ollama_llm_model, "prompt": prompt, "stream": True}
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                f"{settings.ollama_base_url}/api/generate", json=payload
            ) as resp:
                async for line in resp.content:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            if "response" in data:
                                yield data["response"]
                        except Exception:
                            pass


class _OpenAILLM:
    def __init__(self, client):
        self._client = client

    async def generate(self, prompt: str) -> str:
        import asyncio
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: self._client.chat.completions.create(
                model=settings.openai_llm_model,
                messages=[{"role": "user", "content": prompt}],
            ),
        )
        return resp.choices[0].message.content or ""

    async def stream(self, prompt: str):
        import asyncio
        loop = asyncio.get_event_loop()
        stream = await loop.run_in_executor(
            None,
            lambda: self._client.chat.completions.create(
                model=settings.openai_llm_model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            ),
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class _AnthropicLLM:
    def __init__(self, client):
        self._client = client

    async def generate(self, prompt: str) -> str:
        import asyncio
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: self._client.messages.create(
                model=settings.anthropic_model,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            ),
        )
        return resp.content[0].text

    async def stream(self, prompt: str):
        import asyncio
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def _sync_stream():
            try:
                with self._client.messages.stream(
                    model=settings.anthropic_model,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": prompt}],
                ) as s:
                    for text in s.text_stream:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        asyncio.ensure_future(loop.run_in_executor(None, _sync_stream))
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
