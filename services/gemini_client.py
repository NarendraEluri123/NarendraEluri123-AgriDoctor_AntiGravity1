"""Gemini API client helpers, image validation, and farmer-friendly error handling."""

from io import BytesIO
from typing import Tuple
from PIL import Image, UnidentifiedImageError
from google import genai
from google.genai.errors import APIError

from config import (
    CURATED_GEMINI_MODELS,
    MAX_IMAGE_SIZE_MB,
    SUPPORTED_MIME_TYPES,
)


class AgriDoctorError(Exception):
    """Domain-specific error with a clear, farmer-friendly message."""


def create_gemini_client(api_key: str) -> genai.Client:
    """Create and validate a Gemini API client using the supplied API key."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise AgriDoctorError(
            "Please enter your Gemini API key in the sidebar before running a diagnosis."
        )
    if len(cleaned_key) < 15:
        raise AgriDoctorError(
            "The Gemini API key entered looks too short. Please paste a valid key from Google AI Studio."
        )
    try:
        return genai.Client(api_key=cleaned_key)
    except Exception as exc:
        raise AgriDoctorError(f"Could not initialize the Gemini API client: {exc}") from exc


def list_available_gemini_models(api_key: str) -> list[str]:
    """Fetch active Gemini models supporting generateContent for the supplied API key."""
    client = create_gemini_client(api_key)
    try:
        discovered: list[str] = []
        for model in client.models.list():
            name = getattr(model, "name", "") or ""
            if name.startswith("models/"):
                name = name[len("models/") :]
            if not name.startswith("gemini"):
                continue

            lowered = name.lower()
            if any(
                skip in lowered
                for skip in (
                    "embedding",
                    "imagen",
                    "veo",
                    "aqa",
                    "tts",
                    "audio",
                    "live",
                    "robotics",
                    "computer-use",
                )
            ):
                continue

            supported = getattr(model, "supported_actions", None) or getattr(
                model, "supported_generation_methods", None
            )
            if supported:
                supported_lower = [str(item).lower() for item in supported]
                if not any("generatecontent" in item for item in supported_lower):
                    continue

            if name not in discovered:
                discovered.append(name)

        if not discovered:
            return list(CURATED_GEMINI_MODELS)

        # Put curated defaults first if available, followed by remaining models sorted
        prioritized = [m for m in CURATED_GEMINI_MODELS if m in discovered]
        others = sorted(m for m in discovered if m not in prioritized)
        return prioritized + others
    except APIError as exc:
        raise AgriDoctorError(format_gemini_api_error(exc)) from exc
    except Exception as exc:
        raise AgriDoctorError(f"Unable to fetch Gemini models: {exc}") from exc


def format_gemini_api_error(exc: Exception) -> str:
    """Translate Gemini SDK errors into clear, actionable messages."""
    raw = str(exc)
    lowered = raw.lower()

    if any(token in lowered for token in ("api_key_invalid", "invalid api key", "api key not valid", "401", "unauthenticated")):
        return (
            "Your Gemini API key appears invalid or unauthorized. "
            "Please double-check the key copied from Google AI Studio and try again."
        )
    if any(token in lowered for token in ("403", "permission_denied", "permission denied")):
        return (
            "Access was denied for this Gemini API key or model. "
            "Verify that the Gemini API is enabled and your key has permission for the selected model."
        )
    if any(token in lowered for token in ("429", "quota", "resource_exhausted", "rate limit")):
        return (
            "The Gemini API rate limit or quota has been reached. "
            "Please wait a minute and try again, or switch to a lighter model (such as gemini-2.5-flash-lite)."
        )
    if any(token in lowered for token in ("404", "not found", "model_not_found")):
        return (
            "The selected Gemini model is not available for your API key. "
            "Click 'Load Available Models' in the sidebar and choose an active model."
        )
    if any(token in lowered for token in ("timeout", "timed out", "deadline", "connection", "getaddrinfo", "network")):
        return (
            "Could not reach the Gemini API service due to a network or timeout issue. "
            "Please check your internet connection and try again."
        )
    return f"Gemini API error: {raw}"


def validate_and_prepare_image(
    file_bytes: bytes, filename: str
) -> Tuple[bytes, str, Image.Image]:
    """Validate an uploaded JPG/JPEG/PNG image and return normalized bytes, mime type, and PIL image."""
    if not file_bytes:
        raise AgriDoctorError("The uploaded image file is empty. Please choose a valid JPG, JPEG, or PNG photo.")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise AgriDoctorError(
            f"The uploaded image is {size_mb:.1f} MB, which exceeds the {MAX_IMAGE_SIZE_MB} MB limit. "
            "Please upload a smaller or compressed photo."
        )

    extension = filename.rsplit(".", 1)[-1].upper() if "." in filename else ""
    if extension not in SUPPORTED_MIME_TYPES:
        raise AgriDoctorError(
            "Unsupported file type. Please upload a crop or leaf photo in JPG, JPEG, or PNG format."
        )

    try:
        image = Image.open(BytesIO(file_bytes))
        image.verify()
        # Re-open after verify() since verify() leaves the file pointer unusable
        image = Image.open(BytesIO(file_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise AgriDoctorError(
            "Could not read the uploaded image. The file may be corrupted or not a real JPG/PNG image."
        ) from exc

    # Normalize to RGB JPEG for JPEG uploads, or RGBA/RGB PNG for PNG uploads
    pil_format = (image.format or extension).upper()
    if pil_format not in ("JPEG", "PNG"):
        pil_format = "PNG" if extension == "PNG" else "JPEG"

    output = BytesIO()
    if pil_format == "JPEG":
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        image.save(output, format="JPEG", quality=92)
        mime_type = "image/jpeg"
    else:
        if image.mode not in ("RGB", "RGBA", "L"):
            image = image.convert("RGB")
        image.save(output, format="PNG")
        mime_type = "image/png"

    normalized_bytes = output.getvalue()
    # Keep display copy in RGB for consistent Streamlit rendering
    display_image = image.convert("RGB") if image.mode not in ("RGB", "RGBA") else image
    return normalized_bytes, mime_type, display_image
