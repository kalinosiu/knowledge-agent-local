from __future__ import annotations

import os
import re
import secrets
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from knowledge_agent import __version__
from knowledge_agent.config import (
    UPLOADS_DIR,
    AgentSettings,
    SettingsStore,
    ensure_data_dirs,
)
from knowledge_agent.ingestion import ALLOWED_EXTENSIONS, IngestionService
from knowledge_agent.providers import (
    CodexLoginManager,
    CodexProvider,
    ProviderError,
    get_provider,
    load_local_whisper,
    local_whisper_status,
)
from knowledge_agent.rag import KnowledgeEmptyError, RagService
from knowledge_agent.store import KnowledgeStore
from knowledge_agent.telegram import TelegramService

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testserver", "testclient"}


class SettingsUpdate(BaseModel):
    agent_name: str | None = Field(default=None, min_length=1, max_length=80)
    provider: Literal["codex", "openai", "openai_compatible"] | None = None
    api_key: str | None = None
    api_base_url: str | None = None
    chat_model: str | None = None
    codex_model: str | None = None
    codex_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] | None = None
    vision_model: str | None = None
    transcription_provider: Literal[
        "local_whisper", "openai", "openai_compatible"
    ] | None = None
    transcription_api_key: str | None = None
    transcription_api_base_url: str | None = None
    transcription_model: str | None = None
    whisper_model_size: Literal["tiny", "base", "small", "medium", "large-v3"] | None = None
    embedding_provider: Literal["local", "openai", "openai_compatible"] | None = None
    embedding_api_key: str | None = None
    embedding_api_base_url: str | None = None
    embedding_model: str | None = None
    video_frame_interval_seconds: int | None = Field(default=None, ge=5, le=300)
    video_max_frames: int | None = Field(default=None, ge=4, le=200)
    system_prompt: str | None = Field(default=None, max_length=12_000)
    top_k: int | None = Field(default=None, ge=1, le=15)
    telegram_bot_token: str | None = None
    telegram_allowed_chat_id: str | None = None
    clear_api_key: bool = False
    clear_transcription_api_key: bool = False
    clear_embedding_api_key: bool = False
    clear_telegram_token: bool = False


class NoteBody(BaseModel):
    title: str = Field(default="Notatka", max_length=300)
    text: str = Field(min_length=20, max_length=2_000_000)


class YoutubeBody(BaseModel):
    url: str = Field(min_length=10, max_length=2000)
    mode: Literal["full", "transcript_only"] = "full"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12_000)


class ChatBody(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, KnowledgeEmptyError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, (ValueError, ProviderError, FileNotFoundError, ImportError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Błąd aplikacji: {str(exc)[:800]}")


def create_app(
    *,
    knowledge_store: KnowledgeStore | None = None,
    settings_store: SettingsStore | None = None,
) -> FastAPI:
    ensure_data_dirs()
    config = settings_store or SettingsStore()
    store = knowledge_store or KnowledgeStore(settings_getter=config.load)
    rag = RagService(store, config.load)
    ingestion = IngestionService(store, config.load)
    telegram = TelegramService(config.load, rag.ask, store.stats)
    codex_login = CodexLoginManager()
    write_token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        telegram.start()
        yield
        telegram.stop()

    application = FastAPI(
        title="Knowledge Agent",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    application.state.config = config
    application.state.store = store
    application.state.rag = rag
    application.state.ingestion = ingestion
    application.state.telegram = telegram
    application.state.codex_login = codex_login
    application.state.write_token = write_token

    @application.middleware("http")
    async def localhost_guard(request: Request, call_next):
        client_host = request.client.host if request.client else ""
        request_host = (request.url.hostname or "").lower()
        if client_host not in LOCAL_HOSTS or request_host not in LOCAL_HOSTS:
            return JSONResponse(status_code=403, content={"detail": "localhost only"})

        origin = request.headers.get("origin")
        if origin:
            origin_host = (urlparse(origin).hostname or "").lower()
            if origin_host not in LOCAL_HOSTS:
                return JSONResponse(status_code=403, content={"detail": "invalid origin"})

        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and request.headers.get("x-knowledge-token") != write_token
        ):
            return JSONResponse(status_code=403, content={"detail": "invalid write token"})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @application.get("/")
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/bootstrap")
    def bootstrap() -> dict:
        return {
            "version": __version__,
            "write_token": write_token,
            "max_upload_mb": int(os.getenv("KNOWLEDGE_AGENT_MAX_UPLOAD_MB", "1024")),
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        }

    @application.get("/api/status")
    def status() -> dict:
        settings = config.load()
        codex_state = codex_login.status() if settings.provider == "codex" else None
        return {
            "ok": True,
            "version": __version__,
            "provider": settings.provider,
            "provider_ready": (
                bool(codex_state and codex_state["logged_in"])
                if settings.provider == "codex"
                else bool(settings.api_key)
            ),
            "codex_installed": bool(shutil.which("codex")),
            "codex_logged_in": bool(codex_state and codex_state["logged_in"]),
            "telegram": telegram.status(),
            "whisper": local_whisper_status(settings),
            **store.stats(),
        }

    @application.get("/api/settings")
    def get_settings() -> dict:
        return config.load().public_dict()

    @application.put("/api/settings")
    def update_settings(body: SettingsUpdate) -> dict:
        current = config.load().model_dump()
        values = body.model_dump(
            exclude_none=True,
            exclude={
                "clear_api_key",
                "clear_transcription_api_key",
                "clear_embedding_api_key",
                "clear_telegram_token",
            },
        )
        api_key = values.pop("api_key", None)
        transcription_api_key = values.pop("transcription_api_key", None)
        embedding_api_key = values.pop("embedding_api_key", None)
        telegram_token = values.pop("telegram_bot_token", None)
        current.update(values)
        if body.clear_api_key:
            current["api_key"] = ""
        elif api_key is not None and api_key.strip():
            current["api_key"] = api_key.strip()
        if body.clear_transcription_api_key:
            current["transcription_api_key"] = ""
        elif transcription_api_key is not None and transcription_api_key.strip():
            current["transcription_api_key"] = transcription_api_key.strip()
        if body.clear_embedding_api_key:
            current["embedding_api_key"] = ""
        elif embedding_api_key is not None and embedding_api_key.strip():
            current["embedding_api_key"] = embedding_api_key.strip()
        if body.clear_telegram_token:
            current["telegram_bot_token"] = ""
        elif telegram_token is not None and telegram_token.strip():
            current["telegram_bot_token"] = telegram_token.strip()
        proposed = AgentSettings.model_validate(current)
        embedding_change = None
        if hasattr(store, "reconfigure_embeddings"):
            embedding_change = store.reconfigure_embeddings(proposed)
        saved = config.save(proposed)
        telegram.reload()
        response = saved.public_dict()
        response["embedding_change"] = embedding_change
        return response

    @application.post("/api/settings/test-provider")
    def test_provider() -> dict:
        try:
            settings = config.load()
            provider = get_provider(settings)
            if isinstance(provider, CodexProvider):
                return {"ok": True, "detail": provider.login_status()}
            answer = provider.generate(
                system_prompt="Jesteś testem połączenia.",
                user_prompt="Odpowiedz dokładnie jednym słowem: OK",
            )
            return {"ok": True, "detail": answer[:200]}
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/settings/test-telegram")
    def test_telegram() -> dict:
        try:
            return TelegramService.test_connection(config.load())
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/codex/status")
    def codex_status() -> dict:
        return codex_login.status()

    @application.post("/api/codex/login")
    def codex_start_login() -> dict:
        try:
            return codex_login.start()
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/whisper/test")
    def test_whisper() -> dict:
        try:
            settings = config.load()
            load_local_whisper(settings)
            return {"ok": True, **local_whisper_status(settings)}
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/embeddings/test")
    def test_embeddings() -> dict:
        try:
            return store.test_embeddings()
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/sources")
    def list_sources() -> dict:
        return {"items": store.list_sources(), "stats": store.stats()}

    @application.delete("/api/sources/{source_id}")
    def delete_source(source_id: str) -> dict:
        if not re.fullmatch(r"[0-9a-f]{24}", source_id):
            raise HTTPException(status_code=400, detail="Nieprawidłowy identyfikator źródła.")
        if not store.delete_source(source_id):
            raise HTTPException(status_code=404, detail="Nie znaleziono źródła.")
        return {"ok": True}

    @application.post("/api/ingest/note")
    def ingest_note(body: NoteBody) -> dict:
        try:
            return ingestion.ingest_note(body.title, body.text)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/ingest/youtube")
    def ingest_youtube(body: YoutubeBody) -> dict:
        try:
            return ingestion.ingest_youtube(body.url, body.mode)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/ingest/file")
    def ingest_file(
        file: Annotated[UploadFile, File()],
        context: Annotated[str, Form()] = "",
    ) -> dict:
        original_name = Path(file.filename or "upload").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Nieobsługiwany format: {suffix}")
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem)[:100]
        destination = UPLOADS_DIR / f"{uuid4().hex[:12]}-{safe_stem}{suffix}"
        max_bytes = int(os.getenv("KNOWLEDGE_AGENT_MAX_UPLOAD_MB", "1024")) * 1024 * 1024
        total = 0
        try:
            with destination.open("wb") as output:
                while chunk := file.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(
                            f"Plik przekracza limit {max_bytes // (1024 * 1024)} MB."
                        )
                    output.write(chunk)
            return ingestion.ingest_file(destination, original_name, context)
        except Exception as exc:
            destination.unlink(missing_ok=True)
            raise _http_error(exc) from exc
        finally:
            file.file.close()

    @application.post("/api/chat")
    def chat(body: ChatBody) -> dict:
        try:
            return rag.ask(
                body.question,
                [message.model_dump() for message in body.history],
            )
        except Exception as exc:
            raise _http_error(exc) from exc

    return application


app = create_app()


def main() -> None:
    import uvicorn

    port = int(os.getenv("KNOWLEDGE_AGENT_PORT", "8765"))
    uvicorn.run("knowledge_agent.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
