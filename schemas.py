from typing import Literal, Optional
from pydantic import BaseModel, Field

StepStatus = Literal["correct", "root_error", "inherited_error"]

ErrorTaxonomy = Literal[
    "none",
    "sign_error",
    "distribution_error",
    "algebraic_manipulation",
    "formula_or_identity_error",
    "arithmetic_error",
    "transposition_error",
    "conceptual_error",
]


class BilingualText(BaseModel):
    en: str = Field(..., description="Concise English text for a Class 10 student.")
    hinglish: str = Field(
        ..., description="Natural Roman-script Hinglish (Hindi + English math terms)."
    )


class StepAnalysis(BaseModel):
    step_number: int = Field(..., ge=1, description="1-indexed sequential step number.")
    transcribed_latex: str = Field(
        ..., description="KaTeX-compatible LaTeX of what the student wrote."
    )
    transcribed_plain: str = Field(
        ..., description="Plain editable math text, e.g. '2x - 6 = 10'."
    )
    status: StepStatus
    error_type: ErrorTaxonomy = "none"
    bbox: list[int] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="2D bounding box [ymin, xmin, ymax, xmax] normalized to 0-1000 integers.",
    )
    margin_note: Optional[BilingualText] = Field(
        default=None,
        description="Required for root_error (Level 1 targeted nudge, 1 sentence, no answer). Null for correct steps.",
    )
    inherited_reason: Optional[BilingualText] = Field(
        default=None,
        description="Short 1-line note for inherited_error explaining it only failed due to the root error.",
    )


class NotebookDiagnosis(BaseModel):
    is_valid_math_attempt: bool = Field(
        ...,
        description="False if image is blurry, non-math, or has no readable student steps.",
    )
    rejection_reason: Optional[BilingualText] = Field(
        default=None, description="Populated only when is_valid_math_attempt is False."
    )
    problem_statement_latex: str = Field(
        default="", description="Transcribed Class 10 problem statement in KaTeX LaTeX."
    )
    topic: str = Field(
        default="",
        description="Short CBSE/NCERT topic tag, e.g. 'Quadratic Equations', 'Trigonometry'.",
    )
    all_correct: bool = Field(
        default=False,
        description="True if every step and the final answer are mathematically valid.",
    )
    root_error_step: Optional[int] = Field(
        default=None,
        description="step_number of the FIRST root_error, or null if all_correct.",
    )
    steps: list[StepAnalysis] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    session_id: str
    diagnosis: NotebookDiagnosis


class VerifyStepRequest(BaseModel):
    session_id: str
    step_number: int = Field(..., ge=1)
    student_input: str = Field(..., min_length=1, max_length=300)


class ScaffoldBlank(BaseModel):
    template_parts: list[str] = Field(
        ...,
        description="Text segments split around blanks, e.g. ['2x ', ' 6 = 10'] for 1 blank.",
    )
    blank_placeholders: list[str] = Field(
        ...,
        description="Short hint inside each blank, e.g. ['+ or -'] or ['number']. Length = len(template_parts) - 1.",
    )


class VerifyStepResponse(BaseModel):
    is_correct: bool
    is_spoiler_request: bool = False
    hint_level: Literal[1, 2, 3]
    feedback: BilingualText
    resolved_latex: Optional[str] = Field(
        default=None, description="Clean KaTeX of the student's verified correct step."
    )
    scaffold: Optional[ScaffoldBlank] = Field(
        default=None,
        description="Populated ONLY when is_correct=False and hint_level=3.",
    )
    unlocked_next_step: Optional[int] = Field(
        default=None,
        description="Next inherited_error step_number unlocked after fixing root_error.",
    )


class SampleItem(BaseModel):
    id: str
    title: str
    topic: str
    image_url: str
