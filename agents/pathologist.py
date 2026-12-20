"""Agent 1: Pathologist Agent - Crop disease diagnosis from plant/leaf images using Gemini Vision."""

import json
import time
from typing import Tuple
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import ValidationError

from config import DEFAULT_VISION_MODEL, PATHOLOGIST_SYSTEM_INSTRUCTION
from models import PathologistReport
from services.gemini_client import AgriDoctorError, format_gemini_api_error


def build_handoff_payload(report: PathologistReport) -> str:
    """Serialize the Pathologist Agent's report as a structured handoff packet for Agent 2."""
    packet = {
        "from_agent": "Pathologist Agent (Visual Crop Diagnosis)",
        "to_agent": "Extension Officer Agent (Farmer Advisory)",
        "diagnostic_report": report.model_dump(),
    }
    return json.dumps(packet, indent=2, ensure_ascii=False)


class PathologistAgent:
    """Analyzes uploaded crop or leaf images with a Gemini vision-capable LLM."""

    def __init__(self, client: genai.Client, model_name: str = DEFAULT_VISION_MODEL) -> None:
        self.client = client
        self.model_name = model_name

    def diagnose(
        self,
        image_bytes: bytes,
        mime_type: str,
        crop_hint: str = "",
        region_hint: str = "",
        image_dimensions: str = "",
    ) -> Tuple[PathologistReport, float]:
        """Inspect the crop image and return (PathologistReport, elapsed_seconds)."""
        context_lines = [
            "Please examine the attached crop/plant-leaf image carefully.",
            "Identify visible symptoms, suspected disease (or confirm if healthy), potential causes, confidence level, and possible alternative diagnoses.",
            "If the image is blurry, too dark, obstructed, non-plant, or insufficient for a reliable diagnosis, set is_image_sufficient to false and request a clearer image instead of guessing.",
            "Prepare notes_for_extension_officer so the Extension Officer Agent can write the farmer advisory using your exact observations.",
        ]
        if crop_hint.strip():
            context_lines.append(f"Farmer-provided crop hint (verify visually): {crop_hint.strip()}")
        if region_hint.strip():
            context_lines.append(f"Farmer-provided region/location context: {region_hint.strip()}")
        if image_dimensions:
            context_lines.append(f"Image resolution metadata: {image_dimensions}")

        prompt_text = "\n".join(context_lines)
        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

        start = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[image_part, prompt_text],
                config=types.GenerateContentConfig(
                    system_instruction=PATHOLOGIST_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=PathologistReport,
                    temperature=0.2,
                ),
            )
        except APIError as exc:
            raise AgriDoctorError(
                f"Pathologist Agent failed: {format_gemini_api_error(exc)}"
            ) from exc
        except Exception as exc:
            raise AgriDoctorError(
                f"Pathologist Agent encountered an unexpected error: {exc}"
            ) from exc
        elapsed = time.perf_counter() - start

        report = self._parse_response(response)
        return report, elapsed

    @staticmethod
    def _parse_response(response: object) -> PathologistReport:
        """Safely parse and validate the Gemini response into a PathologistReport."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, PathologistReport):
            return parsed
        if isinstance(parsed, dict):
            try:
                return PathologistReport.model_validate(parsed)
            except ValidationError as exc:
                raise AgriDoctorError(
                    f"Pathologist Agent returned an incomplete diagnostic structure: {exc}"
                ) from exc

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise AgriDoctorError(
                "Pathologist Agent received an empty response from Gemini. "
                "The image may have been blocked by safety filters or the request timed out. "
                "Please try another clear plant-leaf photo."
            )

        try:
            return PathologistReport.model_validate_json(raw_text)
        except ValidationError as exc:
            raise AgriDoctorError(
                f"Pathologist Agent could not parse the diagnostic output into the required format: {exc}"
            ) from exc
