"""
從本機 Neo4j 實際存在的 databases 掃描，產生 registry.json。
用法：python generate_registry.py
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# ── 設定 ──────────────────────────────────────────────────────────────────────

NEO4J_URI = "bolt://localhost:7689"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "kg_test_2024"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUTPUT_PATH = Path("registry_local.json")
TOP_CONCEPT_LIMIT = 20
INSTANCE_ID = "local"

# 要掃描的 databases（跳過空的）
TARGET_DBS = [
    {"db_name": "kgai9ef9fb0c", "name": "Palantir", "description": "Palantir 公司、產品與生態系知識"},
    {"db_name": "kgdd3f0293",   "name": "AIAutomation", "description": "AI、自動化與機器人相關技術"},
    {"db_name": "kgb1d814ce",   "name": "SoftwareFramework", "description": "程式語言與軟體框架"},
    {"db_name": "kgai8782d79e", "name": "DesignMaterial", "description": "設計材質與視覺概念"},
]

# ── 主程式 ────────────────────────────────────────────────────────────────────

def get_top_concepts(session, limit: int) -> list[dict]:
    result = session.run(
        """
        MATCH (e:Entity) WITH e, count{(e)-[]->()} AS deg
        ORDER BY deg DESC LIMIT $lim
        RETURN e.name AS name, e.type AS type, deg
        """,
        lim=limit,
    )
    return [{"name": r["name"], "score": round(r["deg"] / max(r["deg"], 1), 4)} for r in result]


def get_counts(session) -> tuple[int, int, int]:
    e = session.run("MATCH (e:Entity) RETURN count(e) AS c").single()["c"]
    r = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    d = session.run("MATCH (d:Document) RETURN count(d) AS c").single()["c"]
    return e, r, d


def make_fingerprint(concepts: list[dict], model: SentenceTransformer) -> list[float]:
    names = [c["name"] for c in concepts if c["name"].strip()]
    if not names:
        return []
    vecs = model.encode(names)
    avg = vecs.mean(axis=0)
    return [round(float(v), 4) for v in avg]


def main():
    print(f"連接 Neo4j：{NEO4J_URI}")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    print(f"載入 embedding 模型：{EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    skills = []
    for db_cfg in TARGET_DBS:
        db = db_cfg["db_name"]
        print(f"\n掃描 {db}（{db_cfg['name']}）...")
        try:
            with driver.session(database=db) as s:
                entity_count, relation_count, document_count = get_counts(s)
                if entity_count == 0:
                    print(f"  跳過（無資料）")
                    continue

                concepts = get_top_concepts(s, TOP_CONCEPT_LIMIT)
                fingerprint = make_fingerprint(concepts, model)

                skill = {
                    "instance_id": INSTANCE_ID,
                    "kb_id": str(uuid.uuid4()),
                    "name": db_cfg["name"],
                    "description": db_cfg["description"],
                    "language": "zh-TW",
                    "last_sync": datetime.now(timezone.utc).isoformat(),
                    "is_local": True,
                    "db_name": db,
                    "aura_uri": None,
                    "read_token": None,
                    "tags": [],
                    "top_concepts": concepts,
                    "fingerprint_vector": fingerprint,
                    "entity_count": entity_count,
                    "relation_count": relation_count,
                    "document_count": document_count,
                }
                skills.append(skill)
                print(f"  Entity={entity_count}, Relation={relation_count}, Concepts={len(concepts)}")
        except Exception as e:
            print(f"  失敗：{e}")

    driver.close()

    registry = {
        "version": "1.0",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "skills": skills,
    }

    OUTPUT_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 已寫入 {OUTPUT_PATH.resolve()}（{len(skills)} 個 KB）")


if __name__ == "__main__":
    main()
