import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services.chat_service import process_chat_question

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The question to answer")
    subject: Literal["mathematics", "english"] = Field(
        ..., description="Subject area: mathematics or english"
    )


@router.post("/chat")
def chat(payload: ChatRequest) -> JSONResponse:
    logger.info("Received POST /chat request for subject='%s'", payload.subject)
    try:
        result = process_chat_question(text=payload.text, subject=payload.subject)
        logger.info("Completed POST /chat request successfully")
        return JSONResponse(content=result, status_code=200)
    except ValueError as exc:
        logger.error("JSON guard validation failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Invalid JSON response from agent: {exc}") from exc
    except Exception as exc:
        logger.error("Error processing /chat request: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to process chat request: {exc}") from exc