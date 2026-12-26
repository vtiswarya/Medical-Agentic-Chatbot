
import base64
import io
import secrets
from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    UploadFile
)
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

from app.config import settings
from app.agent import graph


# --------------------------------------------------
# PATH AND APPLICATION SETUP
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Medical Agent Educational API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS.split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Conversation-ID"]
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )
    image_data: str | None = None


# --------------------------------------------------
# API AUTHENTICATION
# --------------------------------------------------

def auth(authorization: str | None):
    if settings.API_TOKEN and not secrets.compare_digest(
        authorization or "",
        f"Bearer {settings.API_TOKEN}"
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )


# --------------------------------------------------
# IMAGE UNDERSTANDING
# --------------------------------------------------

def inspect_image(data: str | None):

    if not data:
        return ""

    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured"
        )

    try:
        header, payload = data.split(",", 1)

        mime = header.split(";")[0].split(":")[1]

        if mime not in (
            "image/jpeg",
            "image/png",
            "image/webp"
        ):
            raise ValueError(
                "Only JPEG, PNG and WebP images are supported"
            )

        # Reject oversized encoded data before decoding.
        if len(payload) > 7_000_000:
            raise ValueError("Image must be under 5 MB")

        raw = base64.b64decode(
            payload,
            validate=True
        )

        if len(raw) > 5_000_000:
            raise ValueError("Image must be under 5 MB")

    except (ValueError, IndexError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}"
        )

    try:
        client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            timeout=45
        )

        result = client.chat.completions.create(
            model=settings.OPENAI_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe only objectively visible "
                                "medical-relevant features. Do not "
                                "diagnose, estimate severity, or "
                                "claim that an illness is absent. "
                                "If the image is unclear, say so."
                            )
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data
                            }
                        }
                    ]
                }
            ],
            max_tokens=300
        )

        return result.choices[0].message.content or ""

    except HTTPException:
        raise

    except Exception as exc:
        print("Image error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Image analysis failed. Check OpenAI credentials and model access."
        )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home():
    return (
        ROOT / "templates" / "index.html"
    ).read_text(encoding="utf-8")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "configured": bool(
            settings.OPENAI_API_KEY
            and settings.PINECONE_API_KEY
        ),
        "vision": bool(
            settings.OPENAI_API_KEY
            and settings.OPENAI_VISION_MODEL
        ),
        "tavily": bool(settings.TAVILY_API_KEY)
    }


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post("/api/chat")
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):

    auth(authorization)

    if not settings.OPENAI_API_KEY or not settings.PINECONE_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Set OPENAI_API_KEY and PINECONE_API_KEY in .env"
        )

    history = [
        item
        for item in payload.history
        if (
            item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        )
    ][:10]

    # Reuse the conversation ID for persistent memory.
    thread_id = conversation_id or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        observation = inspect_image(payload.image_data)

        state = graph.invoke(
            {
                "question": payload.message,
                "history": history,
                "image_description": observation,
                "kb": [],
                "web": [],
                "answer": "",
                "route": ""
            },
            config=config
        )

        return {
            "answer": state["answer"],

            "sources": [
                {
                    "type": "pdf",
                    "page": item["page"],
                    "score": item["score"]
                }
                for item in state["kb"]
            ] + [
                {
                    "type": "web",
                    "url": item["url"],
                    "title": item["title"]
                }
                for item in state["web"]
            ],

            "tools": (
                ["pinecone"]
                + (
                    ["tavily"]
                    if (
                        state["route"] == "web"
                        and settings.TAVILY_API_KEY
                    )
                    else []
                )
                + (
                    ["vision"]
                    if observation
                    else []
                )
            ),

            "conversation_id": thread_id
        }

    except HTTPException:
        raise

    except Exception as exc:
        print("Chat error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail=(
                "AI service failed. Check server logs, "
                "credentials, Pinecone index, and connectivity."
            )
        )


# --------------------------------------------------
# VOICE TRANSCRIPTION
# --------------------------------------------------

@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None)
):

    auth(authorization)

    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured"
        )

    data = await file.read(10_000_001)

    if len(data) > 10_000_000:
        raise HTTPException(
            status_code=413,
            detail="Audio exceeds 10 MB"
        )

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty"
        )

    audio = io.BytesIO(data)
    audio.name = "voice.webm"

    try:
        result = OpenAI(
            api_key=settings.OPENAI_API_KEY
        ).audio.transcriptions.create(
            model="whisper-1",
            file=audio
        )

        return {
            "text": result.text
        }

    except Exception as exc:
        print("Transcription error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Speech transcription unavailable"
        )


# --------------------------------------------------
# TEXT-TO-SPEECH
# --------------------------------------------------

@app.post("/api/speak")
def speak(
    payload: dict,
    authorization: str | None = Header(default=None)
):

    auth(authorization)

    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured"
        )

    text = str(payload.get("text", ""))[:3000]

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Missing text"
        )

    try:
        speech = OpenAI(
            api_key=settings.OPENAI_API_KEY
        ).audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text
        )

        return Response(
            content=speech.content,
            media_type="audio/mpeg"
        )

    except Exception as exc:
        print("Speech error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Speech synthesis unavailable"
        )
