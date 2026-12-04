"""Offline checks for Digital Red Pen: no API key or network needed.

Gemini is replaced by canned answers, so this tests OUR code: the hint-level
state machine (1 -> 2 -> 3), the anti-spoiler rule, step locking, the
single-root-error post-processor, bbox clamping and upload validation.

Run from the repo root:  python scripts/offline_check.py
"""

import asyncio
import io
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException, UploadFile  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

import gemini_service  # noqa: E402
import main  # noqa: E402
from schemas import (  # noqa: E402
    BilingualText,
    NotebookDiagnosis,
    ScaffoldBlank,
    StepAnalysis,
    VerifyStepRequest,
)

PASSED = 0


def check(condition: bool, label: str) -> None:
    global PASSED
    if not condition:
        print(f"FAIL  {label}")
        sys.exit(1)
    PASSED += 1
    print(f"ok    {label}")


def note(text: str) -> BilingualText:
    return BilingualText(en=text, hinglish=text)


def make_diagnosis() -> NotebookDiagnosis:
    """Same shape as sample_quadratic.jpg: Step 2 is the root error."""
    def step(n, status, plain):
        return StepAnalysis(
            step_number=n,
            transcribed_latex=plain,
            transcribed_plain=plain,
            status=status,
            bbox=[100 * n, 100, 100 * n + 60, 700],
            margin_note=note("Look at the sign outside the bracket?") if status == "root_error" else None,
        )

    return NotebookDiagnosis(
        is_valid_math_attempt=True,
        problem_statement_latex="x^2 - 2(x - 3) = 9",
        topic="Quadratic Equations",
        root_error_step=2,
        steps=[
            step(1, "correct", "x^2 - 2(x - 3) - 9 = 0"),
            step(2, "root_error", "x^2 - 2x - 6 - 9 = 0"),
            step(3, "inherited_error", "x^2 - 2x - 15 = 0"),
            step(4, "inherited_error", "(x - 5)(x + 3) = 0"),
        ],
    )


# --- Fake Gemini: each verify call pops the next canned answer -------------
CANNED: deque = deque()


async def fake_call(_fn):
    return CANNED.popleft()


gemini_service._get_client = lambda: None
gemini_service._call_with_retry_and_timeout = fake_call


def gemini_says(is_correct=False, spoiler=False, scaffold=None, resolved=None):
    CANNED.append(
        gemini_service._GeminiVerifyOutput(
            is_correct=is_correct,
            is_spoiler_request=spoiler,
            feedback=note("feedback"),
            resolved_latex=resolved,
            scaffold=scaffold,
        )
    )


def new_session() -> str:
    sid = "test-session"
    diag = gemini_service.post_process_diagnosis(make_diagnosis())
    main._store_session(
        sid,
        {
            "diagnosis": diag,
            "active_step": diag.root_error_step,
            "hint_level": 1,
            "attempt_history": [],
            "resolved_steps": set(),
            "resolved_edits": {},
        },
    )
    return sid


async def verify(sid, step, text):
    return await main.verify_step(
        VerifyStepRequest(session_id=sid, step_number=step, student_input=text)
    )


async def expect_http(coro, status, label):
    try:
        await coro
    except HTTPException as exc:
        check(exc.status_code == status, f"{label} -> HTTP {status}")
        return
    check(False, f"{label} -> expected HTTP {status}")


async def test_state_machine():
    print("\n[state machine]")
    sid = new_session()
    s = main.SESSIONS[sid]

    gemini_says(spoiler=True)
    r = await verify(sid, 2, "just tell me the answer")
    check(r.is_spoiler_request and not r.is_correct, "spoiler request refused")
    check(r.hint_level == 1 and s["hint_level"] == 1, "spoiler keeps hint level 1")
    check(s["attempt_history"] == [], "spoiler not added to attempt history")

    gemini_says()
    r = await verify(sid, 2, "x^2 - 2x - 6 - 9 = 0")
    check(r.hint_level == 2 and r.scaffold is None, "wrong #1 -> level 2, no scaffold")

    # Gemini returns a bad scaffold (2 placeholders for 1 blank); backend must fix it.
    gemini_says(scaffold=ScaffoldBlank(template_parts=["x^2 - 2x ", " 6 - 9 = 0"], blank_placeholders=["+ or -", "extra"]))
    r = await verify(sid, 2, "x^2 - 2x - 6 = 9")
    check(r.hint_level == 3 and r.scaffold is not None, "wrong #2 -> level 3 with scaffold")
    check(len(r.scaffold.blank_placeholders) == len(r.scaffold.template_parts) - 1, "scaffold blanks normalised")

    gemini_says(scaffold=None)
    r = await verify(sid, 2, "x^2 - 2x * 6 - 9 = 0")
    check(r.hint_level == 3 and r.scaffold is not None, "wrong #3 stays level 3, fallback scaffold")
    check(len(s["attempt_history"]) == 3, "three wrong attempts recorded")

    await expect_http(verify(sid, 3, "x^2 - 2x - 3 = 0"), 400, "locked step 3 before root fixed")

    gemini_says(is_correct=True, resolved="x^2 - 2x + 6 - 9 = 0")
    r = await verify(sid, 2, "x^2 - 2x + 6 - 9 = 0")
    check(r.is_correct and r.unlocked_next_step == 3, "correct fix unlocks step 3")
    check(s["hint_level"] == 1 and s["attempt_history"] == [], "hint level and history reset")
    check(s["resolved_edits"][2] == "x^2 - 2x + 6 - 9 = 0", "corrected line stored for later context")

    await expect_http(verify(sid, 2, "anything"), 400, "re-submitting resolved step")

    gemini_says(is_correct=True, resolved="x^2 - 2x - 3 = 0")
    r = await verify(sid, 3, "x^2 - 2x - 3 = 0")
    check(r.unlocked_next_step == 4 and s["active_step"] == 4, "step 3 fixed -> step 4 unlocked")

    gemini_says(is_correct=True, resolved="(x - 3)(x + 1) = 0")
    r = await verify(sid, 4, "(x - 3)(x + 1) = 0")
    check(r.unlocked_next_step is None and s["active_step"] is None, "last step fixed -> all done")

    await expect_http(verify("missing", 2, "x"), 404, "unknown session")


def test_post_processing():
    print("\n[post-processing]")
    d = make_diagnosis()
    d.steps[2].status = "root_error"  # Gemini wrongly marks a second root error
    d.steps[2].margin_note = note("x")
    d.steps[0].bbox = [-50, 1200, -60, 1300]  # out of range and inverted
    out = gemini_service.post_process_diagnosis(d)
    roots = [s.step_number for s in out.steps if s.status == "root_error"]
    check(roots == [2], "only one root error kept")
    check(out.steps[2].status == "inherited_error" and out.steps[2].margin_note is None, "second root downgraded to inherited")
    ymin, xmin, ymax, xmax = out.steps[0].bbox
    check(0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, f"bbox clamped to {out.steps[0].bbox}")

    d = make_diagnosis()
    d.steps[1].status = "inherited_error"  # inherited with no root before it
    out = gemini_service.post_process_diagnosis(d)
    check(out.steps[1].status == "root_error" and out.root_error_step == 2, "orphan inherited promoted to root")

    d = make_diagnosis()
    for s in d.steps:
        s.status = "correct"
    out = gemini_service.post_process_diagnosis(d)
    check(out.all_correct and out.root_error_step is None, "all-correct sheet detected")

    d = NotebookDiagnosis(is_valid_math_attempt=False)
    out = gemini_service.post_process_diagnosis(d)
    check(out.rejection_reason is not None and out.steps == [], "non-math image gets a rejection reason")


def upload(data: bytes, mime: str) -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename="x", headers=Headers({"content-type": mime}))


async def test_uploads():
    print("\n[upload validation]")

    async def fake_analyze(_bytes, _mime):
        return gemini_service.post_process_diagnosis(make_diagnosis())

    main.analyze_notebook_image = fake_analyze

    await expect_http(main.analyze_notebook(file=upload(b"GIF89a", "image/gif"), sample_id=None), 400, "gif upload")
    await expect_http(main.analyze_notebook(file=upload(b"\0" * (8 * 1024 * 1024 + 1), "image/png"), sample_id=None), 413, "upload over 8 MB")
    await expect_http(main.analyze_notebook(file=None, sample_id=None), 400, "no file and no sample")
    await expect_http(main.analyze_notebook(file=None, sample_id="nope"), 404, "unknown sample id")

    r = await main.analyze_notebook(file=None, sample_id="quadratic")
    check(r.session_id in main.SESSIONS and r.diagnosis.root_error_step == 2, "sample analysis creates a session")

    main.SESSIONS.clear()
    for _ in range(main.MAX_SESSIONS + 5):
        await main.analyze_notebook(file=None, sample_id="quadratic")
    check(len(main.SESSIONS) == main.MAX_SESSIONS, "session store capped at 100 (FIFO)")


if __name__ == "__main__":
    test_post_processing()
    asyncio.run(test_state_machine())
    asyncio.run(test_uploads())
    print(f"\nAll {PASSED} offline checks passed.")
