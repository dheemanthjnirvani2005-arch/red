import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from gemini_service import analyze_notebook_image, verify_student_step
from schemas import (
    AnalyzeResponse,
    SampleItem,
    VerifyStepRequest,
    VerifyStepResponse,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_SESSIONS = 100

SAMPLES: list[SampleItem] = [
    SampleItem(
        id="quadratic",
        title="Sample 1: Quadratic Equation",
        topic="Quadratic Equations",
        image_url="/static/samples/sample_quadratic.jpg",
    ),
    SampleItem(
        id="trig",
        title="Sample 2: Trigonometry Identity",
        topic="Trigonometry",
        image_url="/static/samples/sample_trig.jpg",
    ),
]

SAMPLE_FILES: dict[str, Path] = {
    "quadratic": SAMPLES_DIR / "sample_quadratic.jpg",
    "trig": SAMPLES_DIR / "sample_trig.jpg",
}

# In-memory session store capped at MAX_SESSIONS via FIFO eviction.
SESSIONS: dict[str, dict] = {}

app = FastAPI(title="Digital Red Pen — AI Maths Tutor", version="1.0.0")

STATIC_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _store_session(session_id: str, session_data: dict) -> None:
    if len(SESSIONS) >= MAX_SESSIONS:
        oldest_key = next(iter(SESSIONS))
        SESSIONS.pop(oldest_key, None)
    SESSIONS[session_id] = session_data


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/samples", response_model=list[SampleItem])
async def list_samples() -> list[SampleItem]:
    return SAMPLES


@app.post("/analyze-notebook", response_model=AnalyzeResponse)
async def analyze_notebook(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
) -> AnalyzeResponse:
    if file is None and not sample_id:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded image file or a sample_id.",
        )

    if file is not None:
        mime_type = (file.content_type or "").lower().strip()
        if mime_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Upload JPEG, PNG, or WebP.",
            )
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 8 MB maximum file size.",
            )
    else:
        sample_path = SAMPLE_FILES.get(sample_id or "")
        if sample_path is None or not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample notebook not found.")
        image_bytes = sample_path.read_bytes()
        mime_type = "image/jpeg"

    try:
        diagnosis = await analyze_notebook_image(image_bytes, mime_type)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Gemini analysis timed out. Please retry.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to analyze notebook image: {exc}",
        ) from exc

    session_id = uuid.uuid4().hex
    _store_session(
        session_id,
        {
            "diagnosis": diagnosis,
            "active_step": diagnosis.root_error_step,
            "hint_level": 1,
            "attempt_history": [],
            "resolved_steps": set(),
            "resolved_edits": {},
        },
    )

    return AnalyzeResponse(session_id=session_id, diagnosis=diagnosis)


@app.post("/verify-step", response_model=VerifyStepResponse)
async def verify_step(req: VerifyStepRequest) -> VerifyStepResponse:
    session = SESSIONS.get(req.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session expired or not found. Please re-analyze the notebook.",
        )

    diagnosis = session["diagnosis"]
    step = next(
        (s for s in diagnosis.steps if s.step_number == req.step_number),
        None,
    )
    if step is None:
        raise HTTPException(status_code=404, detail="Step not found in diagnosis.")

    if step.status == "correct" or req.step_number in session["resolved_steps"]:
        raise HTTPException(
            status_code=400, detail="This step is already marked correct."
        )

    if session["active_step"] is not None and req.step_number != session["active_step"]:
        raise HTTPException(
            status_code=400,
            detail=f"Step {req.step_number} is locked. Fix Step {session['active_step']} first.",
        )

    next_inherited_step = next(
        (
            s.step_number
            for s in diagnosis.steps
            if s.step_number > req.step_number
            and s.status == "inherited_error"
            and s.step_number not in session["resolved_steps"]
        ),
        None,
    )

    try:
        response, next_hint_level = await verify_student_step(
            diagnosis=diagnosis,
            step=step,
            student_input=req.student_input.strip(),
            current_hint_level=session["hint_level"],
            attempt_history=list(session["attempt_history"]),
            unlocked_next_step=next_inherited_step,
            resolved_edits=session.get("resolved_edits", {}),
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Verification timed out. Please try clicking Check Fix again.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to verify step: {exc}",
        ) from exc

    if response.is_spoiler_request:
        # Never mutate hint_level or attempt_history on spoiler requests
        return response

    if response.is_correct:
        session["resolved_steps"].add(req.step_number)
        session.setdefault("resolved_edits", {})[req.step_number] = (
            response.resolved_latex or req.student_input.strip()
        )
        session["active_step"] = next_inherited_step
        session["hint_level"] = 1
        session["attempt_history"] = []
    else:
        session["attempt_history"].append(req.student_input.strip())
        session["hint_level"] = next_hint_level

    return response
