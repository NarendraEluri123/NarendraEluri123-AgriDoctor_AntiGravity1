"""Pydantic data models for structured multi-agent communication in Agri Doctor."""

from typing import Literal
from pydantic import BaseModel, Field


class AlternativeDiagnosis(BaseModel):
    """A plausible alternative condition considered by the Pathologist Agent."""

    condition_name: str = Field(
        description="Name of the alternative disease, pest damage, or stress condition."
    )
    likelihood: Literal["Moderate", "Low", "Possible"] = Field(
        description="Qualitative likelihood relative to the primary suspected disease."
    )
    reasoning: str = Field(
        description="Short visual reasoning explaining why this alternative is possible."
    )


class PathologistReport(BaseModel):
    """Structured diagnostic output produced by the Pathologist Agent."""

    is_image_sufficient: bool = Field(
        description="True if the image clearly shows a plant/crop enough for visual assessment; False if blurry, dark, obstructed, too far, or non-plant."
    )
    image_quality_issue: str = Field(
        default="",
        description="Specific reason the image is unclear or insufficient. Empty string if image is sufficient.",
    )
    image_retake_guidance: list[str] = Field(
        default_factory=list,
        description="Practical instructions for taking a clearer photo when the image is insufficient.",
    )
    crop_identified: str = Field(
        description="Identified crop or plant name (or 'Unknown' if not clearly recognizable)."
    )
    health_status: Literal[
        "Diseased",
        "Healthy",
        "Uncertain / Needs Clearer Image",
        "Non-Plant / Insufficient",
    ] = Field(description="Overall visual health assessment.")
    suspected_disease: str = Field(
        description="Primary suspected disease/issue, 'No obvious disease detected', or 'Unable to determine reliably from this image'."
    )
    confidence_level: Literal["High", "Medium", "Low", "Not Applicable"] = Field(
        description="Qualitative confidence in the primary visual assessment."
    )
    confidence_score_note: str = Field(
        description="Plain-language explanation of the confidence level and visual limitations."
    )
    observed_symptoms: list[str] = Field(
        default_factory=list,
        description="Concrete visual observations directly seen in the image.",
    )
    potential_causes: list[str] = Field(
        default_factory=list,
        description="Likely underlying causes (e.g., fungal pathogen, bacterial infection, virus, insect pest, nutrient/environmental stress).",
    )
    alternative_diagnoses: list[AlternativeDiagnosis] = Field(
        default_factory=list,
        description="Other plausible diseases or conditions to keep in mind (empty if image insufficient or clearly healthy).",
    )
    pathologist_summary: str = Field(
        description="Short diagnostic summary explaining what was seen on the plant."
    )
    requires_expert_verification: bool = Field(
        default=True,
        description="Whether in-person agronomist/extension or lab confirmation is advised.",
    )
    notes_for_extension_officer: str = Field(
        description="Direct handoff memo addressed to the Extension Officer Agent summarizing key risks, uncertainties, and priorities."
    )


class TreatmentOption(BaseModel):
    """A safe, categorized management option recommended by the Extension Officer Agent."""

    category: Literal[
        "Cultural / Sanitation",
        "Biological / Organic",
        "Chemical (If Needed)",
        "Monitoring / Care",
    ] = Field(description="Type of management practice.")
    option_name: str = Field(
        description="Simple name of the practice or treatment category (no fabricated dosages or brand prescriptions)."
    )
    how_to_apply_safely: str = Field(
        description="Plain-language guidance on applying this practice safely without inventing chemical dosages."
    )
    safety_and_label_note: str = Field(
        description="Key safety reminder, local guideline note, or product-label instruction."
    )


class ExtensionOfficerReport(BaseModel):
    """Structured farmer-friendly advisory produced by the Extension Officer Agent."""

    advisory_title: str = Field(
        description="Short, clear title for the farmer's advisory report."
    )
    acknowledgment_of_pathologist_findings: str = Field(
        description="Explicit summary referencing the Pathologist Agent's report and handoff memo."
    )
    greeting_and_plain_summary: str = Field(
        description="Friendly, easy-to-read summary for the farmer explaining what may be happening."
    )
    urgency_level: Literal["Low", "Moderate", "High", "Recheck Needed"] = Field(
        description="How quickly the farmer should take action."
    )
    immediate_remedial_actions: list[str] = Field(
        default_factory=list,
        description="Step-by-step actions the farmer can take right away.",
    )
    preventive_measures: list[str] = Field(
        default_factory=list,
        description="Practical ways to stop the issue from spreading or returning.",
    )
    crop_care_recommendations: list[str] = Field(
        default_factory=list,
        description="General watering, airflow, soil, sunlight, and nutrition care tips.",
    )
    safe_treatment_options: list[TreatmentOption] = Field(
        default_factory=list,
        description="Categorized safe management options, prioritizing non-chemical options first.",
    )
    chemical_treatment_guidance: str = Field(
        description="Guidance on whether chemical treatments are appropriate. Must NOT invent pesticide dosages; always defer to product labels and local agricultural authorities."
    )
    safety_precautions: list[str] = Field(
        default_factory=list,
        description="Essential safety reminders for the farmer, family, livestock, and environment.",
    )
    when_to_consult_local_expert: str = Field(
        description="Clear signs showing when to visit a local agricultural extension officer, plant clinic, or agronomist."
    )
    monitoring_checklist: list[str] = Field(
        default_factory=list,
        description="Simple items to check over the next 7 to 14 days.",
    )
    follow_up_photo_tips: list[str] = Field(
        default_factory=list,
        description="Tips for taking a follow-up photo (especially important if the uploaded photo was unclear).",
    )


class WorkflowMetadata(BaseModel):
    """Audit trail metadata proving sequential multi-agent execution."""

    timestamp_utc: str
    pathologist_model: str
    extension_officer_model: str
    language: str
    crop_hint: str
    region_hint: str
    image_filename: str
    image_dimensions: str
    image_format: str
    pathologist_duration_sec: float
    extension_officer_duration_sec: float


class AgriDoctorResult(BaseModel):
    """Complete combined output from the two-agent Agri Doctor workflow."""

    pathologist_report: PathologistReport
    handoff_payload_json: str
    extension_officer_report: ExtensionOfficerReport
    metadata: WorkflowMetadata
    combined_text_report: str
