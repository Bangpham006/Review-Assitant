from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ActionTier(str, Enum):
    MUST_FIX = "MUST_FIX"
    SHOULD_FIX = "SHOULD_FIX"
    AUTO_PASS = "AUTO_PASS"


class SignalSource(str, Enum):
    AI_DISCREPANCY = "AI"
    RULE_ENGINE = "RULE"
    VISIBILITY = "VISIBILITY"


class ViolationCode(str, Enum):
    AI_MISSING_OBJECT = "AI_MISSING_OBJECT"
    AI_EXTRA_BOX = "AI_EXTRA_BOX"
    AI_WRONG_CLASS = "AI_WRONG_CLASS"
    AI_LOOSE_TIGHT_BOX = "AI_LOOSE_TIGHT_BOX"
    RULE_OCCLUSION_MISSING = "RULE_OCCLUSION_MISSING"
    RULE_SCHEMA_INVALID = "RULE_SCHEMA_INVALID"
    RULE_GEOMETRY_INVALID = "RULE_GEOMETRY_INVALID"
    VIS_LOW_VISIBILITY_GLOBAL = "VIS_LOW_VISIBILITY_GLOBAL"
    VIS_LOW_VISIBILITY_BOX = "VIS_LOW_VISIBILITY_BOX"


class NormalizedBox(BaseModel):
    box_id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    occluded: bool = False
    truncated: bool = False
    confidence: Optional[float] = None
    raw_attributes: Dict[str, str] = Field(default_factory=dict)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


class NormalizedFrame(BaseModel):
    frame_id: str
    frame_index: int
    image_path: str
    width: int
    height: int
    annotator: Optional[str] = None
    cvat_task_id: Optional[int] = None
    cvat_job_id: Optional[int] = None
    human_boxes: List[NormalizedBox] = Field(default_factory=list)


class SignalViolation(BaseModel):
    code: ViolationCode
    source: SignalSource
    severity_points: float
    message_vn: str
    target_box: Optional[List[float]] = None
    related_box_id: Optional[str] = None
    target_label: Optional[str] = None
    is_critical: bool = False


class RiskQueueItem(BaseModel):
    run_id: str
    rank: int
    frame_id: str
    frame_index: int
    image_path: str
    risk_score: float = Field(ge=0.0, le=100.0)
    ai_subscore: float
    rule_subscore: float
    vis_subscore: float
    action_tier: ActionTier
    in_review_budget: bool
    cvat_deep_link: Optional[str] = None
    reasons_vn: List[str]
    violations: List[SignalViolation]
    review_status: str = "PENDING"
