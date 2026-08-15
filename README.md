# Knowledge Agent — lokalny, prywatny RAG

Samodzielny panel działający na `http://127.0.0.1:8765`. Pozwala zbudować
prywatną bazę wiedzy z notatek, plików, PDF-ów, obrazów, filmów i transkrypcji
YouTube, a następnie rozmawiać z nią w przeglądarce lub przez Telegram.

## Szybki start na Windows

1. Zainstaluj Python 3.12+. Launcher wykrywa zarówno polecenie `uv`, jak i
   moduł uruchamiany przez `python -m uv`.
2. Kliknij dwukrotnie `start-knowledge-agent.bat` w głównym katalogu projektu.
3. Otwórz **Ustawienia** i wybierz sposób połączenia:
   - `Codex CLI — subskrypcja`: kliknij w panelu **Połącz subskrypcję
     ChatGPT** i dokończ oficjalny device flow;
   - `OpenAI API`: wklej klucz i nazwy modeli;
   - `API zgodne z OpenAI`: dodatkowo podaj bazowy URL dostawcy.
4. Dodaj pierwsze źródło i zadaj pytanie.

Jeżeli na komputerze nie ma jeszcze `uv`, jednorazowo uruchom:

```powershell
python -m pip install --user uv
```

Przy pierwszym indeksowaniu Chroma może jednorazowo pobrać lokalny model
embeddingów. Dane i ustawienia trafiają do `data/knowledge_agent/`, który jest
ignorowany przez Git.

Launcher tworzy własne środowisko `.knowledge-agent-venv` i nie wymaga ręcznej
konfiguracji virtualenv.

Alternatywny start z terminala:

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
uv run python -m knowledge_agent.app
```

## Obsługiwane materiały

- notatki wpisane lub wklejone w panelu;
- `.txt`, `.md`, `.markdown`, `.csv`;
- `.pdf` — lokalna ekstrakcja tekstu przez PyMuPDF lub pdfplumber;
- YouTube w dwóch trybach:
  - **pełny film** — yt-dlp pobiera materiał tymczasowo, Whisper/API
    transkrybuje audio, FFmpeg wybiera klatki z całej długości, a model vision
    wykonuje OCR i opis; do bazy trafiają razem transkrypcja i wiedza wizualna;
  - **tylko napisy** — szybki import gotowej transkrypcji YouTube bez
    pobierania filmu i analizy obrazu;
- `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif` — OCR i opis modelem vision;
- audio — lokalny faster-whisper albo osobne API transkrypcji;
- filmy lokalne — transkrypcja audio oraz analiza klatek, analogicznie do
  pełnego trybu YouTube.

Używaj tylko materiałów, które wolno Ci pobierać i przetwarzać.

## Niezależne modele i klucze

Panel rozdziela trzy role, więc jeden dostawca nie musi obsługiwać wszystkiego:

1. **Model wiedzy/czatu/vision** — odpowiada w czacie i opisuje obrazy oraz
   plansze klatek. Może działać przez Codex z subskrypcji, OpenAI API albo API
   zgodne z OpenAI.
2. **Transkrypcja** — lokalny `faster-whisper` lub osobny klucz, bazowy URL i
   model API. Przycisk **Sprawdź / pobierz model Whisper** przygotowuje wybrany
   model lokalny; pierwsze użycie może pobrać jego pliki.
3. **Embeddingi** — domyślnie lokalny `all-MiniLM-L6-v2` (384 wymiary, bez
   klucza). Opcjonalnie można podać niezależne OpenAI/API-compatible embeddings
   i model, np. `text-embedding-3-small`.

Zmiana providera, URL lub modelu embeddingów tworzy osobną kolekcję i
automatycznie przelicza wszystkie bieżące fragmenty. Dzięki temu wektory o
różnych wymiarach nigdy nie są mieszane.

Codex CLI może odpowiadać i analizować obrazy w ramach zalogowanej subskrypcji,
ale nie jest endpointem transkrypcji audio. Dla filmów należy wybrać:

- lokalny Whisper (domyślnie), albo
- osobne API i model transkrypcji.

YouTube w trybie samych napisów nie wymaga żadnego modelu transkrypcji.

## Telegram

1. Utwórz bota u `@BotFather` i wklej token w Ustawieniach.
2. Zapisz ustawienia i napisz do bota `/start`.
3. Bot poda `chat_id`. Wpisz go do allowlisty w panelu i zapisz ponownie.
4. Dostępne są `/status`, `/clear` oraz zwykłe pytania.

Bez ustawionego `chat_id` bot pokazuje identyfikator, ale nie odpowiada na
pytania. Telegram działa tylko wtedy, gdy lokalny proces Knowledge Agent jest
uruchomiony.

## Bezpieczeństwo

- Uvicorn wiąże się wyłącznie z `127.0.0.1`; aplikacja dodatkowo odrzuca inne
  hosty, klientów i originy.
- Operacje zapisu wymagają losowego tokenu pobieranego przez panel z tego
  samego originu.
- Klucze nie są zwracane przez API panelu. Backend ujawnia tylko informację,
  czy dany sekret został skonfigurowany.
- Sekrety są zapisane lokalnie w `data/knowledge_agent/settings.json`. Jest to
  wygodne dla jednoosobowego localhost, ale bezpieczeństwo nadal zależy od
  konta Windows i ochrony komputera.
- Codex uruchamia się efemerycznie, w pustym katalogu, z sandboxem read-only,
  bez reguł projektu i z instrukcją zakazującą używania narzędzi lub sieci.
- Device flow logowania Codex uruchamia oficjalne `codex login --device-auth`;
  panel pokazuje kod/URL i cyklicznie sprawdza stan, ale nie przechowuje haseł
  ani tokenów ChatGPT.
- Fragmenty RAG są jawnie traktowane jako niezaufane dane, co ogranicza prompt
  injection z przesłanych materiałów.

Nie należy wystawiać portu przez router, tunel, proxy ani uruchamiać serwera z
hostem `0.0.0.0` bez dodania pełnego uwierzytelniania i HTTPS.

## Architektura

- lokalny backend FastAPI i dashboard HTML;
- lokalny Chroma w osobnej kolekcji i katalogu;
- dzielenie długich transkrypcji na nakładające się fragmenty;
- pobieranie napisów YouTube i ekstrakcja PDF;
- selekcja scen, interwały, perceptual-hash dedup i lokalna transkrypcja;
- surowy polling Telegram przez `httpx`;
- sprawdzony parser JSONL dla `codex exec`.

Knowledge Agent nie wymaga Supabase ani zewnętrznej bazy danych.
