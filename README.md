# Digital Red Pen — AI Maths Tutor (Class 10, Seekho Edition)

**Digital Red Pen** replaces generic math chatbot solution dumps with a split-screen diagnostic workspace modeled on how an Indian tuition teacher grades a Class 10 notebook. Using Gemini's native multimodal 2D grounding (default model `gemini-3.1-flash-lite`, configurable via `GEMINI_MODEL`), it circles the single root-error line directly on the student's notebook photo in animated red ink, isolates downstream follow-through mistakes in amber, and guides the student to repair that exact line through a backend-controlled 3-level hint progression with an instant **English / Hinglish** toggle and a strict anti-spoiler guardrail.

## Demo

- **4-Minute Walkthrough Video:** `<ADD_DEMO_VIDEO_LINK_HERE>`
- **Screenshot:** `<ADD_SCREENSHOT: docs/screenshot.png>`
- **Split-Screen Workspace:** Serves directly at `http://localhost:8000` with two pre-loaded Class 10 CBSE samples (`Sample 1: Quadratic Equation` and `Sample 2: Trigonometry Identity`) plus drag-and-drop photo upload.

## Architecture Summary

```text
Browser Upload / Sample
  → FastAPI (main.py: validation, 100-entry FIFO session store)
    → Gemini Structured Output (gemini-3.1-flash-lite by default) (gemini_service.py + schemas.py)
      → Backend Pedagogical State Machine (Level 1 → Level 2 → Level 3 + Anti-Spoiler)
        → Dynamic SVG Ink Overlay (feTurbulence + ResizeObserver) & Interactive Strip (static/index.html)
```

Because the entire UI lives in a single static HTML file using Tailwind CSS CDN, KaTeX CDN, and Vanilla JS served by FastAPI, there is **zero npm/Vite build overhead** and a 4-file codebase (`main.py`, `schemas.py`, `gemini_service.py`, `static/index.html`).

## Local Setup

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your GEMINI_API_KEY in .env
uvicorn main:app --reload
```

**macOS / Linux:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your GEMINI_API_KEY in .env
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000`.

| `.env` variable | Required | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | yes | — |
| `GEMINI_MODEL` | no | `gemini-3.1-flash-lite` (any Gemini model with image input, e.g. `gemini-3.5-flash`) |

## Testing

```bash
# No API key needed: Gemini is mocked, tests the state machine, guardrail,
# single-root-error rule, bbox clamping and upload limits (28 checks).
python scripts/offline_check.py

# Real Gemini calls: start the server first, then in a second terminal
python scripts/live_smoke_test.py
```

The live test runs the Hour 3 sequence on both samples: spoiler request (stays at Hint 1) → wrong fix (Hint 2) → wrong fix (Hint 3 scaffold) → correct fix (next step unlocked).

## Key Engineering Decisions

1. **Native 2D Bounding-Box Grounding vs. OCR Pipelines:** One Gemini call produces step transcriptions, classification (`correct`, `root_error`, `inherited_error`), bilingual notes, and `[ymin, xmin, ymax, xmax]` (0–1000) coordinates in a single structured `NotebookDiagnosis` JSON pass—avoiding brittle Tesseract/OpenCV preprocessing.
2. **Backend-Authoritative Hint Escalation:** `SESSIONS` in `main.py` owns `hint_level` (`1 → 2 → 3`), `attempt_history`, and `active_step`. Even if a client replays requests or sends spoiler prompts (*"just tell me the answer"*, *"direct answer batao"*), the backend enforces state transitions and refuses to advance hints or leak answers.
3. **Algebraic Equivalence Checking:** `POST /verify-step` evaluates mathematical equivalence rather than string matching, accepting reordered terms, equivalent fractions, or unsimplified valid intermediate forms.
4. **Zero-Drift `ResizeObserver` SVG Projection:** The `<img>` renders at its natural aspect ratio inside an `inline-block` `#photo-stage` with an `absolute inset-0` `<svg>` overlay, eliminating `object-fit: contain` letterbox offsets. A `ResizeObserver` re-projects `[ymin, xmin, ymax, xmax]` coordinates instantaneously on resize without replaying the draw-on animation.

## Open-Source Credits

- [FastAPI](https://fastapi.tiangolo.com/) & [Uvicorn](https://www.uvicorn.org/)
- [Pydantic](https://docs.pydantic.dev/)
- [Google GenAI SDK (`google-genai`)](https://pypi.org/project/google-genai/)
- [Tailwind CSS](https://tailwindcss.com/)
- [KaTeX](https://katex.org/)
