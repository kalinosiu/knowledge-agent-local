from __future__ import annotations

import logging
import re
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)


def extract_youtube_id(url: str) -> str | None:
    patterns = [
        r"(?:v=|/v/|youtu\.be/)([a-zA-Z0-9_-]{11})",
        r"(?:embed/)([a-zA-Z0-9_-]{11})",
        r"^([a-zA-Z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_youtube_metadata(video_id: str) -> dict:
    result = {"title": f"YouTube video {video_id}", "publish_date": None}
    try:
        response = httpx.get(
            f"https://www.youtube.com/watch?v={video_id}",
            timeout=8.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        html = response.text
        title_match = re.search(r"<title>(.*?)</title>", html)
        if title_match:
            result["title"] = title_match.group(1).replace(" - YouTube", "").strip()
        date_match = re.search(
            r'"(?:publishDate|uploadDate)"\s*:\s*"(\d{4}-\d{2}-\d{2})',
            html,
        )
        if not date_match:
            date_match = re.search(
                r'<meta itemprop="datePublished" content="(\d{4}-\d{2}-\d{2})',
                html,
            )
        if date_match:
            result["publish_date"] = date_match.group(1)
    except Exception:
        logger.debug("Could not fetch optional YouTube metadata", exc_info=True)
    return result


def fetch_youtube_transcript(url: str) -> tuple[str, str, str | None]:
    from youtube_transcript_api import YouTubeTranscriptApi

    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Nie można odczytać identyfikatora filmu YouTube.")

    api = YouTubeTranscriptApi()
    transcript = None
    for languages in (["en"], ["en-US"], ["en-GB"], ["pl"], ["de"], ["es"], ["fr"]):
        try:
            transcript = api.fetch(video_id, languages=languages)
            break
        except Exception:
            logger.debug("Transcript unavailable for languages %s", languages, exc_info=True)
            continue
    if transcript is None:
        try:
            available = api.list(video_id)
            first = next(iter(available), None)
            if first:
                transcript = first.fetch()
        except Exception:
            logger.debug("Could not fetch the first available transcript", exc_info=True)
    if transcript is None:
        raise RuntimeError("Film nie udostępnia napisów ani transkrypcji.")

    text = " ".join(str(entry.text).strip() for entry in transcript if entry.text)
    metadata = fetch_youtube_metadata(video_id)
    return text, str(metadata["title"]), metadata.get("publish_date")


def extract_pdf_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono PDF: {path}")
    try:
        import pymupdf

        with pymupdf.open(str(path)) as document:
            return "\n\n".join(page.get_text() for page in document).strip()
    except ImportError:
        import pdfplumber

        with pdfplumber.open(path) as document:
            return "\n\n".join(page.extract_text() or "" for page in document.pages).strip()


def parse_showinfo_timestamps(stderr: str) -> list[float]:
    pattern = re.compile(r"\[Parsed_showinfo.*?\]\s+n:\s*\d+.*?pts_time:\s*([\d.]+)")
    return [float(match.group(1)) for match in pattern.finditer(stderr)]


def debounce_frames(frames: list[dict], min_gap: float) -> list[dict]:
    if not frames:
        return []
    result = [frames[0]]
    for frame in frames[1:]:
        if frame["timestamp"] - result[-1]["timestamp"] >= min_gap:
            result.append(frame)
    return result


def _perceptual_hash(filepath: str, hash_size: int = 16) -> int:
    from PIL import Image

    with Image.open(filepath) as source:
        image = source.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
        pixels = list(image.tobytes())
    width = hash_size + 1
    bits = 0
    for y in range(hash_size):
        for x in range(hash_size):
            if pixels[y * width + x] > pixels[y * width + x + 1]:
                bits |= 1 << (y * hash_size + x)
    return bits


def deduplicate_frames(frames: list[dict], threshold: int = 6) -> list[dict]:
    if not frames:
        return []
    result = [frames[0]]
    previous_hash = _perceptual_hash(frames[0]["filepath"])
    for frame in frames[1:]:
        try:
            current_hash = _perceptual_hash(frame["filepath"])
            if (previous_hash ^ current_hash).bit_count() > threshold:
                result.append(frame)
                previous_hash = current_hash
        except (OSError, ValueError):
            result.append(frame)
            previous_hash = 0
    return result
