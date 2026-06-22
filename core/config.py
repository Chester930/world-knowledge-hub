from pydantic_settings import BaseSettings


class Settings(BaseSettings):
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
    # 本機模擬：指向 智慧知識庫 的 registry.json（相對或絕對路徑）
    registry_path: str = "../智慧知識庫/registry.json"
    # 未來：GitHub raw URL 或 Registry API
    registry_url: str = ""

    # ── 查詢行為 ───────────────────────────────────────────────────────────────
    kg_route_threshold: float = 0.20   # 絕對最低門檻，過濾明顯不相關的 KB
    kg_route_ratio: float = 0.92       # 相對門檻：score 須 >= top_score * ratio
    max_kg_per_query: int = 3
    shard_timeout_seconds: float = 5.0
    concept_extraction_max: int = 8

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
