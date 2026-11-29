from pydantic import BaseModel, Field
from typing import Optional, List


class ClinicalSafetyReport(BaseModel):

    Eligible_For_Vaccine: bool = Field(
        ...,
        description='Whether the patient is eligible given risk and guidelines'
    )

    Recommended_Dose_mg: Optional[float] = Field(
        None,
        description='Recommended dose in mg, must respect retrieved guideline bounds'
    )

    Reasoning_Steps: List[str] = Field(
        ...,
        description='Ordered, human-readable reasoning steps behind the decision'
    )

    FDA_Safety_Warnings_Cited: List[str] = Field(
        ...,
        description='Exact guideline snippets the recommendation relies on'
    )

    Disclaimer: str = Field(
        default='Student engineering project output — not real clinical guidance.',
        description='Must always be present in the final report'
    )