import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from knowledge_agent.app import YoutubeBody, create_app
from knowledge_agent.config import AgentSettings, SettingsStore
from knowledge_agent.ingestion import IngestionService, chunk_text
from knowledge_agent.rag import RagService
from knowledge_agent.store import KnowledgeStore, RetrievedChunk
from knowledge_agent.telegram import _safe_error


class FakeStore:
    def __init__(self) -> None:
        self.items = []

    def stats(self) -> dict:
        return {"sources": len(self.items), "chunks": len(self.items), "characters": 0}

    def list_sources(self) -> list:
        return list(self.items)

    def delete_source(self, _source_id: str) -> bool:
        return False

    def query(self, _text: str, top_k: int = 7) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                text="Procedura wymaga zatwierdzenia przez właściciela.",
                source_id="a" * 24,
                title="Procedura.pdf",
                source_type="pdf",
                source_ref="Procedura.pdf",
                chunk_index=0,
                distance=0.12,
            )
        ][:top_k]


class FakeProvider:
    def __init__(self) -> None:
        self.prompt = ""

    def generate(self, *, system_prompt: str, user_prompt: str, image_path=None) -> str:
        self.prompt = system_prompt + "\n" + user_prompt
        return "Wymagane jest zatwierdzenie [1]."


def test_chunk_text_overlaps_and_preserves_content() -> None:
    text = "Ala ma kota. " * 800
    chunks = chunk_text(text, size=500, overlap=80)
    assert len(chunks) > 2
    assert all(100 <= len(chunk) <= 510 for chunk in chunks)
    assert chunks[0][-40:] in chunks[1]


def test_settings_public_dict_never_contains_secrets() -> None:
    settings = AgentSettings(
        api_key="sekret-wiedzy",
        transcription_api_key="sekret-transkrypcji",
        embedding_api_key="sekret-embeddingow",
        telegram_bot_token="bot:sekret",
    )
    public = settings.public_dict()
    assert "api_key" not in public
    assert "transcription_api_key" not in public
    assert "embedding_api_key" not in public
    assert "telegram_bot_token" not in public
    assert public["api_key_configured"] is True
    assert public["transcription_api_key_configured"] is True
    assert public["embedding_api_key_configured"] is True
    assert public["telegram_token_configured"] is True


def test_telegram_errors_never_expose_bot_token() -> None:
    token = "123456:super-secret-token"
    error = RuntimeError(
        f"Client error for https://api.telegram.org/bot{token}/getMe"
    )
    redacted = _safe_error(error, token)
    assert token not in redacted
    assert "***" in redacted


def test_rag_passes_retrieved_source_and_returns_citation(monkeypatch) -> None:
    provider = FakeProvider()
    monkeypatch.setattr("knowledge_agent.rag.get_provider", lambda _settings: provider)
    service = RagService(FakeStore(), lambda: AgentSettings())
    result = service.ask("Kto zatwierdza?")
    assert result["answer"].endswith("[1].")
    assert result["sources"][0]["title"] == "Procedura.pdf"
    assert "Procedura.pdf" in provider.prompt
    assert "niezaufanym" in provider.prompt.lower()


def test_local_api_requires_write_token(tmp_path: Path) -> None:
    settings = SettingsStore(tmp_path / "settings.json")
    application = create_app(knowledge_store=FakeStore(), settings_store=settings)
    with TestClient(application) as client:
        bootstrap = client.get("/api/bootstrap").json()
        denied = client.post(
            "/api/ingest/note", json={"title": "x", "text": "wystarczająco długa notatka testowa"}
        )
        assert denied.status_code == 403
        allowed = client.put(
            "/api/settings",
            headers={"X-Knowledge-Token": bootstrap["write_token"]},
            json={"agent_name": "Test Agent"},
        )
        assert allowed.status_code == 200
        assert allowed.json()["agent_name"] == "Test Agent"
        assert "api_key" not in allowed.json()


def test_youtube_defaults_to_full_multimodal_mode() -> None:
    body = YoutubeBody(url="https://youtube.com/watch?v=abcdefghijk")
    assert body.mode == "full"


def test_embedding_collection_changes_with_model_but_not_secret() -> None:
    first = AgentSettings(
        embedding_provider="openai",
        embedding_api_key="secret-one",
        embedding_model="text-embedding-3-small",
    )
    rotated_key = first.model_copy(update={"embedding_api_key": "secret-two"})
    changed_model = first.model_copy(update={"embedding_model": "text-embedding-3-large"})
    assert KnowledgeStore.collection_name(first) == KnowledgeStore.collection_name(rotated_key)
    assert KnowledgeStore.collection_name(first) != KnowledgeStore.collection_name(changed_model)


def test_embedding_reconfiguration_reindexes_existing_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    settings = AgentSettings()
    store = KnowledgeStore(tmp_path / "chroma", settings_getter=lambda: settings)
    store.add_source(
        title="Źródło",
        source_type="note",
        source_ref="test",
        full_text="To jest wystarczająco długa treść źródła wiedzy.",
        chunks=["To jest wystarczająco długa treść źródła wiedzy."],
    )
    original_builder = KnowledgeStore._embedding_function
    monkeypatch.setattr(
        KnowledgeStore,
        "_embedding_function",
        staticmethod(lambda _settings: original_builder(AgentSettings())),
    )
    changed = settings.model_copy(
        update={
            "embedding_provider": "openai",
            "embedding_api_key": "test-key",
            "embedding_model": "test-model",
        }
    )
    result = store.reconfigure_embeddings(changed)
    assert result["reembedded_chunks"] == 1
    assert store.stats()["sources"] == 1
    assert store.stats()["chunks"] == 1


def test_video_frame_extraction_covers_generated_video(tmp_path: Path) -> None:
    service = IngestionService(FakeStore(), AgentSettings)
    ffmpeg = service._find_ffmpeg()
    video = tmp_path / "sample.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=320x240:rate=5",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(video),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    frames = service._extract_video_frames(
        video,
        tmp_path / "frames",
        interval=1,
        max_frames=4,
    )
    assert 1 <= len(frames) <= 4
    assert all(Path(frame["filepath"]).is_file() for frame in frames)


def test_video_ingest_combines_transcript_and_visual_knowledge(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict = {}

    class CaptureStore:
        def add_source(self, **kwargs) -> dict:
            captured.update(kwargs)
            return {"id": "source", "title": kwargs["title"]}

    service = IngestionService(CaptureStore(), AgentSettings)
    monkeypatch.setattr(service, "_transcribe_media", lambda _path: "treść audio")
    monkeypatch.setattr(
        service,
        "_extract_video_frames",
        lambda *_args, **_kwargs: [
            {"timestamp": 0.0, "filepath": "frame.jpg", "filename": "frame.jpg"}
        ],
    )
    monkeypatch.setattr(
        service,
        "_analyze_frames",
        lambda *_args, **_kwargs: "[t=00:00] treść slajdu",
    )
    result = service._ingest_video(
        tmp_path / "film.mp4",
        title="Film",
        source_type="video",
        source_ref="film.mp4",
    )
    assert "TRANSKRYPCJA AUDIO" in captured["full_text"]
    assert "treść audio" in captured["full_text"]
    assert "treść slajdu" in captured["full_text"]
    assert result["frames_analyzed"] == 1
