import logging
import os

from fastapi import FastAPI

from routers.chat import router as chat_router

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    logger.info("Initializing FastAPI application")
    app = FastAPI(title="Math & English Ollama Agent API")
    app.include_router(chat_router)
    logger.info("Chat router registered")
    return app


app = create_app()