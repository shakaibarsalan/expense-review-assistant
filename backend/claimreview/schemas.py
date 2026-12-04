"""Request and response models.

ClaimIn is the single source of truth for the claim form: the API validates
with it, and the React form is generated from its JSON schema
(GET /api/claims/schema). The `x-ui` keys are hints for the form only.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

Category = Literal[
    "meals",
    "client_entertainment",
    "travel_air",
    "travel_ground",
    "lodging",
    "software",
    "training",
    "office_supplies",
    "other",
]
CATEGORY_LABELS: dict[str, str] = {
    "meals": "Meals (travel or team)",
    "client_entertainment": "Client entertainment",
    "travel_air": "Air travel",
    "travel_ground": "Ground transport",
    "lodging": "Lodging",
    "software": "Software and subscriptions",
    "training": "Training and courses",
    "office_supplies": "Office supplies",
    "other": "Other",
}
Currency = Literal["PKR", "USD", "EUR", "GBP", "AED"]

FlagCode = Literal[
    "over_limit",
    "missing_receipt",
    "duplicate_receipt",
    "late_submission",
    "personal_expense",
    "category_mismatch",
    "vague_purpose",
]
RULE_FLAGS: tuple[str, ...] = ("over_limit", "missing_receipt", "duplicate_receipt", "late_submission")
AI_FLAGS: tuple[str, ...] = ("personal_expense", "category_mismatch", "vague_purpose")
ALL_FLAGS: tuple[str, ...] = RULE_FLAGS + AI_FLAGS

Recommendation = Literal["approve", "request_info", "review"]
HumanDecision = Literal["approve", "request_info", "reject"]

Money = Annotated[
    Decimal,
    Field(gt=0, le=Decimal("10000000"), max_digits=12, decimal_places=2),
    WithJsonSchema({"type": "number", "exclusiveMinimum": 0, "maximum": 10000000, "multipleOf": 0.01}),
]


class ClaimIn(BaseModel):
    """What an employee submits."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, title="Expense claim")

    category: Category = Field(
        title="Category",
        json_schema_extra={"x-ui": {"labels": CATEGORY_LABELS}},
    )
    amount: Money = Field(title="Amount")
    currency: Currency = Field(default="PKR", title="Currency")
    expense_date: date = Field(title="Date of expense", description="When you paid, not when you submit.")
    merchant: str = Field(min_length=2, max_length=120, title="Merchant")
    description: str = Field(
        min_length=10,
        max_length=1000,
        title="Business purpose",
        description="What it was for and why the company should pay. For meals, say who attended.",
        json_schema_extra={"x-ui": {"widget": "textarea"}},
    )
    attendees: int | None = Field(
        default=None,
        ge=1,
        le=200,
        title="Number of people",
        json_schema_extra={"x-ui": {"showWhen": {"category": ["meals", "client_entertainment"]}}},
    )
    nights: int | None = Field(
        default=None,
        ge=1,
        le=60,
        title="Nights",
        json_schema_extra={"x-ui": {"showWhen": {"category": ["lodging"]}}},
    )
    receipt_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9-]{4,40}$",
        title="Receipt number",
        description="The number printed on the receipt or invoice.",
    )

    @field_validator("expense_date")
    @classmethod
    def _not_in_future(cls, value: date, info: ValidationInfo) -> date:
        today = (info.context or {}).get("today") or date.today()
        if value > today:
            raise ValueError("expense date can't be in the future")
        return value

    @model_validator(mode="after")
    def _conditional_fields(self) -> ClaimIn:
        if self.category in ("meals", "client_entertainment") and self.attendees is None:
            raise ValueError("attendees is required for meals and client entertainment")
        if self.category == "lodging" and self.nights is None:
            raise ValueError("nights is required for lodging")
        return self


class Flag(BaseModel):
    code: FlagCode
    source: Literal["rule", "ai"]
    severity: Literal["high", "medium", "low"]
    reason: str
    score: float | None = None
    policy_refs: list[str] = Field(default_factory=list)


class FlagJudgment(BaseModel):
    """One AI flag. `likelihood` is the model's estimate that the flag applies."""

    model_config = ConfigDict(extra="forbid")

    likelihood: float = Field(ge=0, le=1, description="0 = clearly does not apply, 1 = clearly applies")
    reason: str = Field(min_length=3, max_length=400, description="One sentence that points at the claim text")


class Assessment(BaseModel):
    """What the model must return, through the record_assessment tool."""

    model_config = ConfigDict(extra="forbid")

    personal_expense: FlagJudgment = Field(
        description="The purpose is personal or for family, not for the company's work."
    )
    category_mismatch: FlagJudgment = Field(
        description="The description does not fit the chosen category."
    )
    vague_purpose: FlagJudgment = Field(
        description="The description is too vague to tell what was bought and why."
    )
    suggested_category: Category | None = Field(
        default=None, description="Only when category_mismatch is likely: the category that fits."
    )
    policy_refs: list[str] = Field(
        default_factory=list, max_length=5, description="IDs of the policy excerpts you relied on."
    )


class Decision(BaseModel):
    recommendation: Recommendation
    flags: list[Flag]
    priority: int = Field(ge=1, le=3)
    ai_status: Literal["ok", "disabled", "error"]


class ClaimRecord(BaseModel):
    """A stored claim with everything the system decided about it."""

    id: str
    employee_id: str
    employee_name: str = ""
    submitted_at: datetime
    claim: ClaimIn
    amount_pkr: Decimal
    decision: Decision
    status: Literal["pending", "decided"] = "pending"
    shadow: bool = True
    # Queue order. In shadow mode it ignores the AI's flags: a claim jumping to
    # the top of the queue would tell the reviewer what the AI thinks.
    queue_priority: int = Field(default=3, ge=1, le=3)
    ai_model: str | None = None
    prompt_version: str | None = None
    human_decision: HumanDecision | None = None
    human_flags: list[FlagCode] | None = None
    reviewer_id: str | None = None
    reviewer_note: str | None = None
    decided_at: datetime | None = None


class ReviewDecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: HumanDecision
    confirmed_flags: list[FlagCode] = Field(
        default_factory=list, description="Flags the reviewer agrees apply to this claim."
    )
    note: str | None = Field(default=None, max_length=1000)


class AiSettingsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ai_enabled: bool | None = None
    shadow_mode: bool | None = None


class PolicyQuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=5, max_length=500)
