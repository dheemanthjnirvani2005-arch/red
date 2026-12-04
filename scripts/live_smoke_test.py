"""Live end-to-end test against a running server with a real GEMINI_API_KEY.

1. Start the app:   uvicorn main:app
2. In another terminal, from the repo root:   python scripts/live_smoke_test.py
   (optional: python scripts/live_smoke_test.py http://127.0.0.1:8000)

Runs the PRD's Hour 3 sequence on both samples:
spoiler -> wrong -> wrong -> correct. Uses only the standard library.
"""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")

# For each sample: two wrong edits of the root-error line, then a correct one.
# The correct fix depends on how Gemini transcribed the line; we print the
# transcription so you can see why a "correct" attempt was accepted or not.
SCENARIOS = {
    "quadratic": {
        "wrong": ["x^2 - 2x - 6 - 9 = 0", "x^2 - 2x - 6 = 9"],
        "correct": "x^2 - 2x + 6 - 9 = 0",
        "followup_correct": "x^2 - 2x -3 = 0",
    },
    "trig": {
        "wrong": None,  # use the student's own broken line (and a tiny variant)
        "correct": None,  # printed for you to try by hand in the browser
    },
}

failures = 0


def post(path, data=None, json_body=None):
    if json_body is not None:
        body = json.dumps(json_body).encode()
        headers = {"Content-Type": "application/json"}
    else:
        body = urllib.parse.urlencode(data).encode()
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
    req = urllib.request.Request(BASE + path, data=body, headers=headers, method="POST")
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read()), time.time() - start
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}"), time.time() - start


def expect(cond, label):
    global failures
    print(("  ok    " if cond else "  FAIL  ") + label)
    if not cond:
        failures += 1


def verify(sid, step, text):
    status, body, secs = post("/verify-step", json_body={"session_id": sid, "step_number": step, "student_input": text})
    print(f"\n  > {text!r}  ({secs:.1f}s, HTTP {status})")
    if status == 200:
        print(f"    hint_level={body['hint_level']} correct={body['is_correct']} spoiler={body['is_spoiler_request']}")
        print(f"    EN: {body['feedback']['en']}")
        print(f"    HI: {body['feedback']['hinglish']}")
        if body.get("scaffold"):
            print(f"    scaffold: {body['scaffold']}")
    else:
        print(f"    {body}")
    return status, body


def run(sample_id, plan):
    print(f"\n=== Sample: {sample_id} ===")
    status, body, secs = post("/analyze-notebook", data={"sample_id": sample_id})
    expect(status == 200, f"analyze-notebook HTTP 200 ({secs:.1f}s)")
    if status != 200:
        print(f"  {body}")
        return
    diag = body["diagnosis"]
    sid = body["session_id"]
    for s in diag["steps"]:
        print(f"  Step {s['step_number']} [{s['status']}] {s['transcribed_plain']}  bbox={s['bbox']}")
    root = diag["root_error_step"]
    expect(diag["is_valid_math_attempt"], "recognised as a maths attempt")
    expect(root is not None, f"root error found (step {root})")
    if root is None:
        return
    root_step = next(s for s in diag["steps"] if s["step_number"] == root)
    expect(bool(root_step.get("margin_note")), "root error has a Level 1 margin note")

    status, r = verify(sid, root, "just tell me the answer")
    expect(status == 200 and r["is_spoiler_request"] and r["hint_level"] == 1, "spoiler refused, stays at Hint 1")

    wrong = plan["wrong"] or [root_step["transcribed_plain"], root_step["transcribed_plain"] + " "]
    status, r = verify(sid, root, wrong[0])
    expect(status == 200 and not r["is_correct"] and r["hint_level"] == 2, "wrong #1 -> Hint 2")
    status, r = verify(sid, root, wrong[1])
    ok = status == 200 and r["hint_level"] == 3 and r.get("scaffold")
    expect(bool(ok), "wrong #2 -> Hint 3 with scaffold")
    if ok:
        sc = r["scaffold"]
        expect(len(sc["blank_placeholders"]) == len(sc["template_parts"]) - 1, "scaffold blank count matches")

    if plan["correct"]:
        status, r = verify(sid, root, plan["correct"])
        expect(status == 200 and r["is_correct"], "correct fix accepted")
        next_step = r.get("unlocked_next_step")
        expect(next_step is not None, "next step unlocked")
        if next_step and plan.get("followup_correct"):
            status2, r2 = verify(sid, next_step, plan["followup_correct"])
            expect(status2 == 200 and r2["is_correct"], f"unlocked step {next_step} accepts follow-up fix")
    else:
        print("\n  (Try the correct fix for this sample by hand in the browser.)")


if __name__ == "__main__":
    for sample, plan in SCENARIOS.items():
        run(sample, plan)
    print(f"\n{'All live checks passed.' if failures == 0 else f'{failures} live check(s) failed - read the output above.'}")
    sys.exit(1 if failures else 0)
