from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", extra="ignore")

    # ── Neo4j（本機模擬：連同一台 Neo4j）────────────────────────────────────────
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "knowledge123"

    # ── Provider ───────────────────────────────────────────────────────────────
    llm_provider: str = "ollama"
    embedding_provider: str = "local"

    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5:7b"
    ollama_embedding_model: str = "nomic-embed-text"

    local_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    google_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    grok_api_key: str = ""
    grok_model: str = "grok-2"

    # ── Registry ───────────────────────────────────────────────────────────────
    registry_path: str = "../智慧知識庫/registry.json"
    registry_url: str = ""

    # ── 查詢行為 ───────────────────────────────────────────────────────────────
    kg_route_threshold: float = 0.25   # 調高至 0.25，減少無意義查詢觸發 shard
    kg_route_ratio: float = 0.92
    max_kg_per_query: int = 3
    shard_timeout_seconds: float = 5.0
    concept_extraction_max: int = 8
    concept_cache_max: int = 1000      # _concept_cache 最大筆數


settings = Settings()
