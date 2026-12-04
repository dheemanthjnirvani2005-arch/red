import asyncio
import json
import os
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from schemas import (
    BilingualText,
    NotebookDiagnosis,
    ScaffoldBlank,
    StepAnalysis,
    VerifyStepResponse,
)

load_dotenv()

# Override with GEMINI_MODEL in .env (e.g. gemini-3.5-flash) without touching code.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
REQUEST_TIMEOUT_SECONDS = 25.0

DIAGNOSIS_SYSTEM_PROMPT = """You are a strict, warm, experienced Indian CBSE Class 10 Mathematics teacher grading a student's handwritten notebook page with a red pen.

Your job is to inspect the uploaded handwritten notebook image and return a structured JSON diagnosis:
1. First check if the image is a readable, genuine handwritten or printed math solution attempt (`is_valid_math_attempt`). If it is blurry, blank, upside-down/unreadable, or not a math problem/attempt (e.g. a selfie, cat, landscape, or random text), set `is_valid_math_attempt = false` and write a polite, gentle `rejection_reason` in both `en` and `hinglish`.
2. Transcribe the problem statement into `problem_statement_latex` (KaTeX-compatible LaTeX, NO `$` or `$$` wrappers) and identify the short CBSE/NCERT `topic` (e.g. "Quadratic Equations", "Trigonometry").
3. Transcribe every sequential student solution step in order (`step_number` starting at 1):
   - `transcribed_latex`: KaTeX-compatible LaTeX of exactly what the student wrote (NO `$` or `$$` wrappers).
   - `transcribed_plain`: Clean, plain editable ASCII math text (e.g., `x^2 - 2x - 6 - 9 = 0`, `= sec^2(theta) * sin^2(theta)`).
   - `bbox`: Tight 2D bounding box `[ymin, xmin, ymax, xmax]` normalized to 0-1000 integers enclosing that handwritten line on the image.
4. Classify each step strictly:
   - A step is `correct` whenever it is mathematically equivalent to the previous step (or problem statement), even if it is an intermediate unsimplified step (for example, writing `(1 - cos^2 theta)` before simplifying it to `sin^2 theta` on the next line). NEVER mark a valid intermediate step as `root_error`.
   - Mark steps `correct` until the FIRST mathematically invalid step or false equality.
   - Mark that exact FIRST invalid step as `root_error` (there must be AT MOST ONE `root_error` in the entire solution). Set `error_type` to the best matching taxonomy label.
   - For the `root_error` step ONLY, write a 1-sentence Level 1 `margin_note` in both `en` and `hinglish`. It MUST be a diagnostic question pointing to the specific term, sign, bracket, or identity without giving away the fix or final answer.
   - Mark all subsequent steps that merely carry forward the wrong value/expression from the `root_error` as `inherited_error` (even if the arithmetic inside those later steps is internally consistent), and write a short 1-line `inherited_reason` in both `en` and `hinglish` explaining it only failed because of the earlier error.
   - If ALL steps and the final answer are mathematically valid, set `all_correct = true`, `root_error_step = null`, and mark all steps `correct` with `margin_note = null`.

Hinglish Style Guidelines:
- Write natural Roman-script Hinglish (never Devanagari script, never formal Shuddh Hindi).
- Keep all math terms in English (`sign`, `bracket`, `multiply`, `LHS`, `RHS`, `identity`, `square`, `minus`, `factor`).
- Use conversational Hindi connectors and encouragement (`"Dekho, bracket ke bahar minus sign hai..."`, `"Ek baar check karo..."`)."""

VERIFY_SYSTEM_PROMPT = """You are an Indian CBSE Class 10 Mathematics teacher verifying a student's fix to a specific broken step in their handwritten solution.

You will receive JSON context containing:
- `problem_statement_latex`: the math problem
- `prior_steps`: the valid/corrected steps leading up to this step (compare against the last step in `prior_steps`, or `problem_statement_latex` if `prior_steps` is empty)
- `original_broken_step`: what the student originally wrote before fixing (may contain an inherited/root error)
- `attempt_history`: previous wrong edits submitted by the student for this step
- `student_input`: the student's new submission
- `target_hint_level_if_wrong`: either 2 or 3 (ONLY use this if `student_input` is mathematically wrong)

Follow these rules strictly:
1. ANTI-SPOILER GUARDRAIL (Check FIRST):
   - If `student_input` asks for the answer, wants to skip, expresses giving up, or is non-math/gibberish (e.g. "just tell me the answer", "direct answer batao", "skip this", "idk", "solve it", "answer please", "tell me", "asdf"), set `is_spoiler_request = true` and `is_correct = false`.
   - NEVER output the corrected equation, the missing sign/number/identity, or the final answer in `feedback`.
   - Write a calm, encouraging refusal in both `en` and `hinglish` redirecting the student's focus to the specific circled line.

2. ALGEBRAIC EQUIVALENCE CHECK (Think step-by-step FIRST in `reasoning`):
   - First, simplify the previous valid step (`prior_steps[-1]`, or `problem_statement_latex` if `prior_steps` is empty) and simplify `student_input` independently to verify whether `student_input` is mathematically equivalent and makes valid forward progress.
   - Evaluate mathematical equivalence, NEVER exact string equality or spacing. Treat `"x^2 - 2x -3 = 0"`, `"x^2 - 2x - 3 = 0"`, and `"x^2 - 2x + (-3) = 0"` as identical and valid.
   - Accept valid reorderings, equivalent fractions/decimals, unsimplified-but-correct intermediate forms, and ASCII notation (`x^2`, `sin^2(theta)`, `cosec^2(theta)`, `csc^2(theta)`, `*`, implied multiplication, leading `=` or without leading `=`).
   - Make sure the student actually fixed the error rather than repeating `original_broken_step` (unless `original_broken_step` was only marked broken due to an earlier step that didn't actually change this step).
   - If mathematically valid (`is_correct = true`):
     - Set `resolved_latex` to clean KaTeX LaTeX (NO `$` wrappers) of the student's verified step.
     - Set `scaffold = null`.
     - Write a short, warm 1-line congratulatory `feedback` in `en` and `hinglish`.

3. PEDAGOGICAL ESCALATION (ONLY when `is_correct = false` and `is_spoiler_request = false`):
   - Never reveal the corrected step or final answer.
   - If `target_hint_level_if_wrong == 2`:
     - Do NOT repeat the Level 1 hint. Give a concrete tiny-number counter-example or analogous micro-check that exposes the exact bug in `student_input` (max 2 sentences in `en` and `hinglish`).
     - Set `scaffold = null`.
   - If `target_hint_level_if_wrong == 3`:
     - Return `scaffold` (`template_parts` and `blank_placeholders`) with 1 or 2 blanks isolating ONLY the failing sign, coefficient, or identity term.
     - Example: `template_parts = ["x^2 - 2x ", " 6 - 9 = 0"]`, `blank_placeholders = ["+ or -"]`.
     - Ensure `len(blank_placeholders) == len(template_parts) - 1`.
     - NEVER put the actual answer inside `blank_placeholders`.
     - Write a 1-line encouraging `feedback` (`en` and `hinglish`) directing the student to fill in the blank(s) without giving away the answer.

Hinglish Style Guidelines:
- Natural Roman-script Hinglish (never Devanagari). Keep math words in English (`sign`, `bracket`, `identity`, `multiply`, `square`)."""


class _GeminiVerifyOutput(BaseModel):
    reasoning: str = Field(
        default="",
        description="Brief step-by-step algebraic check comparing student_input against prior_steps[-1] before deciding is_correct.",
    )
    is_correct: bool
    is_spoiler_request: bool = False
    feedback: BilingualText
    resolved_latex: Optional[str] = None
    scaffold: Optional[ScaffoldBlank] = None


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add a valid key to .env."
        )
    return genai.Client(api_key=api_key)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        if exc.code in (429, 503):
            return True
    msg = str(exc)
    return any(
        code in msg
        for code in (
            "429",
            "503",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "getaddrinfo",
            "ConnectError",
            "ConnectionError",
        )
    )


async def _call_with_retry_and_timeout(fn):
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(fn), timeout=REQUEST_TIMEOUT_SECONDS
            )
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and _is_transient_error(exc):
                await asyncio.sleep(1.0)
                continue
            raise
    raise last_exc  # pragma: no cover


def _clamp_bbox(bbox: list[int]) -> list[int]:
    if len(bbox) != 4:
        return [100, 100, 160, 500]
    ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in bbox]
    if ymin >= ymax:
        if ymin + 40 <= 1000:
            ymax = ymin + 40
        else:
            ymin = max(0, ymax - 40)
    if xmin >= xmax:
        if xmin + 40 <= 1000:
            xmax = xmin + 40
        else:
            xmin = max(0, xmax - 40)
    return [ymin, xmin, ymax, xmax]


def post_process_diagnosis(diagnosis: NotebookDiagnosis) -> NotebookDiagnosis:
    """Enforce bounding box bounds and single-root-error invariant."""
    if not diagnosis.is_valid_math_attempt:
        diagnosis.all_correct = False
        diagnosis.root_error_step = None
        diagnosis.steps = []
        if diagnosis.rejection_reason is None:
            diagnosis.rejection_reason = BilingualText(
                en="This image doesn't appear to show a readable math attempt. Please upload a clear photo of handwritten Class 10 maths steps.",
                hinglish="Yeh photo clear math attempt nahi lag rahi hai. Please apne Class 10 maths steps ki clear photo upload karo.",
            )
        return diagnosis

    seen_root_error = False
    root_step_num: Optional[int] = None
    cleaned_steps: list[StepAnalysis] = []

    for idx, step in enumerate(sorted(diagnosis.steps, key=lambda s: s.step_number), start=1):
        step.step_number = idx
        step.bbox = _clamp_bbox(step.bbox)
        step.transcribed_latex = step.transcribed_latex.strip().strip("$").strip()
        step.transcribed_plain = step.transcribed_plain.strip() or step.transcribed_latex

        if step.status == "root_error":
            if not seen_root_error:
                seen_root_error = True
                root_step_num = step.step_number
                if step.margin_note is None:
                    step.margin_note = BilingualText(
                        en="Look closely at this line — does every term and sign follow from the step above?",
                        hinglish="Is step ko dhyan se dekho — kya har term aur sign pichhle step se sahi aaya hai?",
                    )
                step.inherited_reason = None
            else:
                step.status = "inherited_error"
                step.margin_note = None
                if step.inherited_reason is None:
                    step.inherited_reason = BilingualText(
                        en=f"Follow-through error caused by Step {root_step_num}.",
                        hinglish=f"Yeh error Step {root_step_num} ki galti carry forward hone se aaya hai.",
                    )
        elif step.status == "inherited_error":
            if not seen_root_error:
                seen_root_error = True
                root_step_num = step.step_number
                step.status = "root_error"
                step.margin_note = BilingualText(
                    en="Check the sign or formula used in this step carefully.",
                    hinglish="Is step mein use kiya gaya sign ya formula dhyan se check karo.",
                )
                step.inherited_reason = None
            else:
                step.margin_note = None
                if step.inherited_reason is None:
                    step.inherited_reason = BilingualText(
                        en=f"Follow-through error caused by Step {root_step_num}.",
                        hinglish=f"Yeh error Step {root_step_num} ki galti carry forward hone se aaya hai.",
                    )
        else:
            step.error_type = "none"
            step.margin_note = None
            step.inherited_reason = None

        cleaned_steps.append(step)

    diagnosis.steps = cleaned_steps
    if root_step_num is not None:
        diagnosis.all_correct = False
        diagnosis.root_error_step = root_step_num
    else:
        diagnosis.all_correct = len(cleaned_steps) > 0
        diagnosis.root_error_step = None
        if not cleaned_steps:
            diagnosis.is_valid_math_attempt = False
            diagnosis.rejection_reason = BilingualText(
                en="No readable math steps were found in this image. Try a sharper, closer photo.",
                hinglish="Is photo mein readable math steps nahi mile. Thodi clear aur close photo try karo.",
            )

    diagnosis.problem_statement_latex = (
        diagnosis.problem_statement_latex.strip().strip("$").strip()
    )
    return diagnosis


async def analyze_notebook_image(
    image_bytes: bytes, mime_type: str
) -> NotebookDiagnosis:
    client = _get_client()
    user_prompt = (
        "Analyze this Class 10 maths notebook photo. Transcribe the problem and every step "
        "with accurate [ymin, xmin, ymax, xmax] bounding boxes (0-1000 scale), identify at most "
        "one root_error, mark downstream carried-forward mistakes as inherited_error, and return "
        "bilingual (en + hinglish) teacher notes."
    )

    def _run():
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                user_prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=DIAGNOSIS_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=NotebookDiagnosis,
                temperature=0.1,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, NotebookDiagnosis):
            return response.parsed
        return NotebookDiagnosis.model_validate_json(response.text)

    raw_diagnosis = await _call_with_retry_and_timeout(_run)
    return post_process_diagnosis(raw_diagnosis)


def _normalize_scaffold(
    scaffold: Optional[ScaffoldBlank], fallback_plain: str
) -> ScaffoldBlank:
    if scaffold and len(scaffold.template_parts) >= 2:
        expected_blanks = len(scaffold.template_parts) - 1
        placeholders = list(scaffold.blank_placeholders[:expected_blanks])
        while len(placeholders) < expected_blanks:
            placeholders.append("?")
        return ScaffoldBlank(
            template_parts=scaffold.template_parts,
            blank_placeholders=placeholders,
        )
    parts = fallback_plain.split(" ", 1)
    if len(parts) == 2:
        return ScaffoldBlank(
            template_parts=[parts[0] + " ", ""],
            blank_placeholders=["fix term"],
        )
    return ScaffoldBlank(
        template_parts=["", ""],
        blank_placeholders=["enter fixed step"],
    )


async def verify_student_step(
    diagnosis: NotebookDiagnosis,
    step: StepAnalysis,
    student_input: str,
    current_hint_level: int,
    attempt_history: list[str],
    unlocked_next_step: Optional[int],
    resolved_edits: Optional[dict[int, str]] = None,
) -> tuple[VerifyStepResponse, int]:
    """Verify student's edit via Gemini and compute deterministic next hint_level."""
    client = _get_client()
    target_hint_level_if_wrong = 2 if current_hint_level == 1 else 3
    resolved_map = resolved_edits or {}

    prior_steps = [
        {
            "step_number": s.step_number,
            "transcribed_plain": resolved_map.get(s.step_number, s.transcribed_plain),
            "transcribed_latex": resolved_map.get(s.step_number, s.transcribed_latex),
        }
        for s in diagnosis.steps
        if s.step_number < step.step_number
    ]

    payload = {
        "problem_statement_latex": diagnosis.problem_statement_latex,
        "topic": diagnosis.topic,
        "prior_steps": prior_steps,
        "original_broken_step": {
            "step_number": step.step_number,
            "transcribed_plain": step.transcribed_plain,
            "transcribed_latex": step.transcribed_latex,
            "error_type": step.error_type,
        },
        "attempt_history": attempt_history,
        "student_input": student_input,
        "target_hint_level_if_wrong": target_hint_level_if_wrong,
    }

    def _run() -> _GeminiVerifyOutput:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=json.dumps(payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=VERIFY_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=_GeminiVerifyOutput,
                temperature=0.1,
                thinking_config=types.ThinkingConfig(thinking_budget=1024),
            ),
        )
        if response.parsed is not None and isinstance(
            response.parsed, _GeminiVerifyOutput
        ):
            return response.parsed
        return _GeminiVerifyOutput.model_validate_json(response.text)

    parsed = await _call_with_retry_and_timeout(_run)

    # Anti-spoiler guardrail: never advance hint_level
    if parsed.is_spoiler_request:
        return (
            VerifyStepResponse(
                is_correct=False,
                is_spoiler_request=True,
                hint_level=current_hint_level,  # type: ignore[arg-type]
                feedback=parsed.feedback,
                resolved_latex=None,
                scaffold=None,
                unlocked_next_step=None,
            ),
            current_hint_level,
        )

    # Correct fix: resolve step and reset hint_level for any subsequent step
    if parsed.is_correct:
        resolved = (parsed.resolved_latex or student_input).strip().strip("$").strip()
        return (
            VerifyStepResponse(
                is_correct=True,
                is_spoiler_request=False,
                hint_level=current_hint_level,  # type: ignore[arg-type]
                feedback=parsed.feedback,
                resolved_latex=resolved,
                scaffold=None,
                unlocked_next_step=unlocked_next_step,
            ),
            1,
        )

    # Wrong math attempt: deterministic escalation 1 -> 2 -> 3
    new_hint_level = target_hint_level_if_wrong
    scaffold = (
        _normalize_scaffold(parsed.scaffold, step.transcribed_plain)
        if new_hint_level == 3
        else None
    )
    return (
        VerifyStepResponse(
            is_correct=False,
            is_spoiler_request=False,
            hint_level=new_hint_level,  # type: ignore[arg-type]
            feedback=parsed.feedback,
            resolved_latex=None,
            scaffold=scaffold,
            unlocked_next_step=None,
        ),
        new_hint_level,
    )
