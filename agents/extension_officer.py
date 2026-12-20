"""Agent 2: Extension Officer Agent - Farmer-friendly advisory generated from Agent 1's report."""

import time
from typing import Tuple
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import ValidationError

from agents.pathologist import build_handoff_payload
from config import DEFAULT_TEXT_MODEL, EXTENSION_OFFICER_SYSTEM_INSTRUCTION
from models import ExtensionOfficerReport, PathologistReport
from services.gemini_client import AgriDoctorError, format_gemini_api_error


class ExtensionOfficerAgent:
    """Turns the Pathologist Agent's structured diagnosis into a simple farmer advisory."""

    def __init__(self, client: genai.Client, model_name: str = DEFAULT_TEXT_MODEL) -> None:
        self.client = client
        self.model_name = model_name

    def create_advisory(
        self,
        pathologist_report: PathologistReport,
        language: str = "English",
        region_hint: str = "",
        handoff_payload_json: str | None = None,
    ) -> Tuple[ExtensionOfficerReport, str, float]:
        """Consume Agent 1's output and return (ExtensionOfficerReport, handoff_json, elapsed_seconds)."""
        payload_json = handoff_payload_json or build_handoff_payload(pathologist_report)

        region_line = (
            f"Farmer's region/location context: {region_hint.strip()}"
            if region_hint.strip()
            else "Farmer's region/location context: Not specified (refer to local agricultural extension office/guidelines)."
        )

        prompt_text = f"""You are receiving the following official diagnostic handoff from the Pathologist Agent.

=== PATHOLOGIST AGENT HANDOFF PACKET (JSON) ===
{payload_json}
=== END OF HANDOFF PACKET ===

Additional Context:
- Target output language: {language}
- {region_line}

Task:
Using ONLY the findings, symptoms, uncertainties, and handoff memo provided above by the Pathologist Agent:
1. Acknowledge what the Pathologist Agent reported so the farmer sees the two-agent collaboration clearly.
2. Explain the situation in simple, supportive, everyday farming language.
3. Provide immediate remedial actions, preventive measures, crop-care recommendations, and safe treatment options.
4. Recommend chemical treatments ONLY when appropriate, following local agricultural guidelines, registered product labels, and safety precautions. DO NOT invent pesticide dosages, spray volumes, mixing ratios, brand names, or exact pre-harvest intervals.
5. If the Pathologist Agent marked is_image_sufficient as false, DO NOT recommend disease-specific or chemical treatments—guide the farmer on how to take a clearer photo and safe general care steps instead.
6. Provide clear safety precautions, a 7-to-14-day monitoring checklist, and guidance on when to consult a local agricultural expert."""

        start = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    system_instruction=EXTENSION_OFFICER_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=ExtensionOfficerReport,
                    temperature=0.35,
                ),
            )
        except APIError as exc:
            raise AgriDoctorError(
                f"Extension Officer Agent failed: {format_gemini_api_error(exc)}"
            ) from exc
        except Exception as exc:
            raise AgriDoctorError(
                f"Extension Officer Agent encountered an unexpected error: {exc}"
            ) from exc
        elapsed = time.perf_counter() - start

        advisory = self._parse_response(response)
        return advisory, payload_json, elapsed

    @staticmethod
    def _parse_response(response: object) -> ExtensionOfficerReport:
        """Safely parse and validate the Gemini response into an ExtensionOfficerReport."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, ExtensionOfficerReport):
            return parsed
        if isinstance(parsed, dict):
            try:
                return ExtensionOfficerReport.model_validate(parsed)
            except ValidationError as exc:
                raise AgriDoctorError(
                    f"Extension Officer Agent returned an incomplete advisory structure: {exc}"
                ) from exc

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise AgriDoctorError(
                "Extension Officer Agent received an empty response from Gemini. Please try again."
            )

        try:
            return ExtensionOfficerReport.model_validate_json(raw_text)
        except ValidationError as exc:
            raise AgriDoctorError(
                f"Extension Officer Agent could not parse the advisory output into the required format: {exc}"
            ) from exc
