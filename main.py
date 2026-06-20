import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from services.shard_query_service import close_local_driver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from core.config import settings
    logger.info(
        f"World Knowledge Hub 啟動 "
        f"[LLM={settings.llm_provider}, Embedding={settings.embedding_provider}]"
    )
    logger.info(f"Registry 來源：{settings.registry_path or settings.registry_url}")
    yield
    await close_local_driver()
    logger.info("World Knowledge Hub 關閉")


app = FastAPI(
    title="World Knowledge Hub",
    description="公共 World Agent — 跨 instance 聯邦知識查詢",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from routers.world import router
app.include_router(router)


@app.get("/health")
async def health():
    from services.registry_service import get_all_skills
    skills = get_all_skills()
    return {
        "status": "ok",
        "version": "0.1.0",
        "kb_count": len(skills),
    }
