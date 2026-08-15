from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Callable

import httpx

from knowledge_agent.config import AgentSettings


def _safe_error(exc: Exception, token: str) -> str:
    """Keep Telegram credentials out of status and API error messages."""
    detail = str(exc)
    if token:
        detail = detail.replace(token, "***")
    return detail[:160]


class TelegramService:
    """Small Telegram Bot API long-polling transport."""

    def __init__(
        self,
        settings_getter: Callable[[], AgentSettings],
        ask_fn: Callable[[str, list[dict]], dict],
        stats_fn: Callable[[], dict],
    ) -> None:
        self.settings_getter = settings_getter
        self.ask_fn = ask_fn
        self.stats_fn = stats_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._status = "wyłączony"
        self._history: dict[str, list[dict]] = defaultdict(list)

    def start(self) -> bool:
        settings = self.settings_getter()
        if not settings.telegram_bot_token:
            self._set_status("brak tokenu")
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="knowledge-agent-telegram", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=3)
        self._thread = None
        self._set_status("wyłączony")

    def reload(self) -> bool:
        self.stop()
        return self.start()

    def status(self) -> str:
        with self._state_lock:
            return self._status

    def _set_status(self, value: str) -> None:
        with self._state_lock:
            self._status = value

    @staticmethod
    def test_connection(settings: AgentSettings) -> dict:
        if not settings.telegram_bot_token:
            raise ValueError("Brak tokenu bota Telegram.")
        token = settings.telegram_bot_token
        try:
            response = httpx.get(
                f"https://api.telegram.org/bot{token}/getMe",
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise RuntimeError(
                f"Nie udało się połączyć z Telegram: {_safe_error(exc, token)}"
            ) from exc
        if not payload.get("ok"):
            raise RuntimeError(payload.get("description") or "Telegram odrzucił token.")
        user = payload.get("result") or {}
        return {"ok": True, "username": user.get("username"), "name": user.get("first_name")}

    def _run(self) -> None:
        settings = self.settings_getter()
        token = settings.telegram_bot_token
        api_url = f"https://api.telegram.org/bot{token}"
        offset = 0
        self._set_status("uruchamianie")
        try:
            initial = httpx.get(
                f"{api_url}/getUpdates",
                params={"timeout": 0, "limit": 100},
                timeout=15,
            )
            initial.raise_for_status()
            updates = initial.json().get("result") or []
            if updates:
                offset = max(int(item.get("update_id", 0)) for item in updates) + 1
            self._set_status("aktywny")
        except Exception as exc:  # noqa: BLE001 - startup failure should not stop the dashboard
            self._set_status(f"błąd połączenia: {_safe_error(exc, token)[:120]}")

        while not self._stop.is_set():
            try:
                response = httpx.get(
                    f"{api_url}/getUpdates",
                    params={"offset": offset, "timeout": 25, "limit": 20},
                    timeout=35,
                )
                response.raise_for_status()
                for update in response.json().get("result") or []:
                    offset = max(offset, int(update.get("update_id", 0)) + 1)
                    self._handle_update(api_url, update)
                self._set_status("aktywny")
            except Exception as exc:  # noqa: BLE001 - keep the long-poll loop alive
                self._set_status(f"ponawianie: {_safe_error(exc, token)[:100]}")
                self._stop.wait(4)

    def _handle_update(self, api_url: str, update: dict) -> None:
        message = update.get("message") or update.get("edited_message") or {}
        chat = message.get("chat") or {}
        chat_id = str(chat.get("id") or "")
        text = str(message.get("text") or "").strip()
        if not chat_id or not text:
            return

        if text.lower().startswith("/start"):
            self._send(
                api_url,
                chat_id,
                "Agent wiedzy działa.\n"
                f"Twój chat_id: {chat_id}\n"
                "Wpisz ten numer w panelu localhost, aby zezwolić na rozmowę.\n"
                "Komendy: /status, /clear",
            )
            return

        settings = self.settings_getter()
        allowed = {
            item.strip()
            for item in settings.telegram_allowed_chat_id.split(",")
            if item.strip()
        }
        if not allowed or chat_id not in allowed:
            self._send(
                api_url,
                chat_id,
                f"Ten czat nie jest jeszcze dozwolony. Ustaw chat_id {chat_id} w panelu.",
            )
            return

        if text.lower().startswith("/clear"):
            self._history.pop(chat_id, None)
            self._send(api_url, chat_id, "Historia rozmowy została wyczyszczona.")
            return
        if text.lower().startswith("/status"):
            stats = self.stats_fn()
            self._send(
                api_url,
                chat_id,
                f"Baza: {stats['sources']} źródeł, {stats['chunks']} fragmentów. "
                f"Provider: {settings.provider}.",
            )
            return

        try:
            history = self._history[chat_id]
            result = self.ask_fn(text, history)
            answer = result["answer"]
            sources = result.get("sources") or []
            if sources:
                unique: list[str] = []
                seen: set[str] = set()
                for source in sources:
                    title = str(source.get("title") or "")
                    if title and title not in seen:
                        seen.add(title)
                        unique.append(f"[{source.get('number')}] {title}")
                    if len(unique) >= 4:
                        break
                answer += "\n\nŹródła:\n" + "\n".join(unique)
            history.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": result["answer"]},
                ]
            )
            del history[:-8]
            self._send(api_url, chat_id, answer)
        except Exception as exc:  # noqa: BLE001 - return provider failures to the chat
            self._send(api_url, chat_id, f"Nie udało się odpowiedzieć: {str(exc)[:700]}")

    @staticmethod
    def _send(api_url: str, chat_id: str, text: str) -> None:
        content = text.strip() or "(pusta odpowiedź)"
        while content:
            if len(content) <= 3900:
                part, content = content, ""
            else:
                split_at = content.rfind("\n", 0, 3900)
                if split_at < 1000:
                    split_at = 3900
                part, content = content[:split_at], content[split_at:].lstrip()
            response = httpx.post(
                f"{api_url}/sendMessage",
                json={"chat_id": chat_id, "text": part},
                timeout=30,
            )
            response.raise_for_status()
            time.sleep(0.05)
