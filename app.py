"""Agri Doctor - Multi-Agent Crop Disease Diagnosis & Farmer Advisory System.

Built entirely with Python and Streamlit (no HTML, CSS, or JavaScript).
Powered by the Google Gemini API.
"""

from datetime import datetime, timezone
import inspect
from io import BytesIO
import json
from typing import Any

from PIL import Image
import streamlit as st

from agents.extension_officer import ExtensionOfficerAgent
from agents.pathologist import PathologistAgent, build_handoff_payload
from config import (
    APP_SUBTITLE,
    APP_TITLE,
    CURATED_GEMINI_MODELS,
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    MAX_IMAGE_SIZE_MB,
    MIN_RECOMMENDED_DIMENSION_PX,
    SUPPORTED_IMAGE_TYPES,
    SUPPORTED_LANGUAGES,
)
from models import (
    AgriDoctorResult,
    ExtensionOfficerReport,
    PathologistReport,
    WorkflowMetadata,
)
from services.gemini_client import (
    AgriDoctorError,
    create_gemini_client,
    list_available_gemini_models,
    validate_and_prepare_image,
)
from services.report_builder import build_combined_text_report


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _parse_streamlit_version() -> tuple[int, int]:
    """Return (major, minor) version tuple for the active Streamlit install."""
    parts = st.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


def _get_button_stretch_kwargs() -> dict[str, Any]:
    """Return compatible full-width kwargs for st.button across Streamlit versions."""
    if _parse_streamlit_version() >= (1, 50):
        return {"width": "stretch"}
    if "use_container_width" in inspect.signature(st.button).parameters:
        return {"use_container_width": True}
    return {}


def _get_image_stretch_kwargs() -> dict[str, Any]:
    """Return compatible full-width kwargs for st.image across Streamlit versions."""
    if _parse_streamlit_version() >= (1, 50):
        return {"width": "stretch"}
    params = inspect.signature(st.image).parameters
    if "use_container_width" in params:
        return {"use_container_width": True}
    if "use_column_width" in params:
        return {"use_column_width": True}
    return {}


BUTTON_STRETCH_KW = _get_button_stretch_kwargs()
IMAGE_STRETCH_KW = _get_image_stretch_kwargs()


def init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "available_models": list(CURATED_GEMINI_MODELS),
        "models_loaded_from_api": False,
        "last_result": None,
        "last_image_bytes": None,
        "last_image_caption": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_bullet_list(items: list[str], empty_message: str = "None reported.") -> None:
    """Render a list of strings using pure Streamlit Markdown bullets."""
    if not items:
        st.write(empty_message)
        return
    for item in items:
        st.markdown(f"- {item}")


def render_sidebar() -> dict[str, str]:
    """Render secure API key input, model selectors, and optional context controls."""
    with st.sidebar:
        st.header("Settings & API Key")
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your Gemini API key",
            help=(
                "Your key is kept only in this active session in memory and is never saved to disk. "
                "Create a key in Google AI Studio."
            ),
        )

        if api_key.strip():
            st.caption("API key entered for this session.")
        else:
            st.caption("Enter your Gemini API key to start diagnosis.")

        if st.button("Load Available Models", **BUTTON_STRETCH_KW):
            if not api_key.strip():
                st.error("Please enter your Gemini API key first.")
            else:
                with st.spinner("Checking active Gemini models for your key..."):
                    try:
                        models = list_available_gemini_models(api_key)
                        st.session_state["available_models"] = models
                        st.session_state["models_loaded_from_api"] = True
                        st.success(f"Loaded {len(models)} active Gemini models.")
                    except AgriDoctorError as exc:
                        st.error(str(exc))

        model_options: list[str] = st.session_state["available_models"]
        vision_default_idx = (
            model_options.index(DEFAULT_VISION_MODEL)
            if DEFAULT_VISION_MODEL in model_options
            else 0
        )
        text_default_idx = (
            model_options.index(DEFAULT_TEXT_MODEL)
            if DEFAULT_TEXT_MODEL in model_options
            else 0
        )

        st.divider()
        st.subheader("Agent Models")
        vision_model = st.selectbox(
            "Pathologist Agent (Vision LLM)",
            options=model_options,
            index=vision_default_idx,
            help="Gemini vision-capable model used to inspect the uploaded crop or leaf photo.",
        )
        text_model = st.selectbox(
            "Extension Officer Agent (Text LLM)",
            options=model_options,
            index=text_default_idx,
            help="Gemini text model used to prepare the farmer-friendly advisory report.",
        )

        st.divider()
        st.subheader("Advisory Preferences")
        language = st.selectbox(
            "Advisory Language",
            options=SUPPORTED_LANGUAGES,
            index=0,
            help="Choose the language for the Extension Officer Agent's advisory.",
        )
        crop_hint = st.text_input(
            "Crop Name (Optional)",
            placeholder="e.g., Tomato, Rice, Wheat",
            help="Optional hint. Leave blank to let the Pathologist Agent detect automatically.",
        )
        region_hint = st.text_input(
            "Region / Country (Optional)",
            placeholder="e.g., Maharashtra, India",
            help="Optional context so guidance references local agricultural extension practices.",
        )

        st.divider()
        st.info(
            "Safety Reminder: Agri Doctor never invents pesticide dosages. "
            "Always follow local agricultural guidelines and registered product labels."
        )

    return {
        "api_key": api_key,
        "vision_model": vision_model,
        "text_model": text_model,
        "language": language,
        "crop_hint": crop_hint,
        "region_hint": region_hint,
    }


def render_workflow_overview() -> None:
    """Display the two-agent workflow overview using pure Streamlit containers."""
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("**Step 1: Upload Photo**")
            st.caption("Upload a clear JPG, JPEG, or PNG photo of the affected crop or leaf.")
    with col2:
        with st.container(border=True):
            st.markdown("**Step 2: Pathologist Agent**")
            st.caption("Examines the image for symptoms, suspected disease, causes, and alternatives.")
    with col3:
        with st.container(border=True):
            st.markdown("**Step 3: Extension Officer Agent**")
            st.caption("Receives Agent 1's report and writes a safe, simple farmer advisory.")


def render_pathologist_section(report: PathologistReport) -> None:
    """Render the Pathologist Agent's structured diagnostic report."""
    st.subheader("Agent 1: Pathologist Agent — Crop Disease Diagnosis")

    if not report.is_image_sufficient:
        st.warning(
            f"Clearer Image Needed: {report.image_quality_issue or 'The uploaded image does not provide enough detail for a reliable diagnosis.'}"
        )
        with st.container(border=True):
            st.markdown("**How to Capture a Better Photo**")
            render_bullet_list(
                report.image_retake_guidance,
                "Take a sharp, well-lit close-up photo showing both affected and healthy leaf areas.",
            )
    elif report.health_status == "Healthy":
        st.success(f"Visual Check: {report.suspected_disease}")
    else:
        st.info(f"Suspected Disease / Condition: {report.suspected_disease}")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**Diagnostic Summary**")
            st.write(f"**Crop Identified:** {report.crop_identified}")
            st.write(f"**Health Status:** {report.health_status}")
            st.write(f"**Confidence Level:** {report.confidence_level}")
            st.caption(report.confidence_score_note)
            st.write(
                "**Expert / Lab Verification:** "
                + (
                    "Recommended to confirm visual findings."
                    if report.requires_expert_verification
                    else "Routine field monitoring advised."
                )
            )
    with col_b:
        with st.container(border=True):
            st.markdown("**Observed Symptoms**")
            render_bullet_list(report.observed_symptoms, "No distinct symptoms observed.")
            st.markdown("**Potential Causes**")
            render_bullet_list(report.potential_causes, "Not determinable from this image.")

    with st.container(border=True):
        st.markdown("**Pathologist Clinical Summary**")
        st.write(report.pathologist_summary)

    with st.container(border=True):
        st.markdown("**Possible Alternative Diagnoses**")
        if report.alternative_diagnoses:
            for alt in report.alternative_diagnoses:
                st.markdown(
                    f"- **{alt.condition_name}** ({alt.likelihood} likelihood): {alt.reasoning}"
                )
        else:
            st.write("No alternative diagnoses listed.")

    with st.container(border=True):
        st.markdown("**Handoff Memo Passed to Extension Officer Agent**")
        st.write(report.notes_for_extension_officer)


def render_extension_officer_section(report: ExtensionOfficerReport) -> None:
    """Render the Extension Officer Agent's farmer-friendly advisory report."""
    st.subheader(f"Agent 2: Extension Officer Agent — {report.advisory_title}")

    urgency_message = f"Urgency Level: {report.urgency_level}"
    if report.urgency_level == "High":
        st.warning(urgency_message)
    elif report.urgency_level == "Recheck Needed":
        st.warning(urgency_message)
    elif report.urgency_level == "Low":
        st.success(urgency_message)
    else:
        st.info(urgency_message)

    with st.container(border=True):
        st.markdown("**Collaboration Check: Findings Received from Pathologist Agent**")
        st.write(report.acknowledgment_of_pathologist_findings)

    with st.container(border=True):
        st.markdown("**Farmer-Friendly Summary**")
        st.write(report.greeting_and_plain_summary)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Immediate Remedial Actions**")
            render_bullet_list(report.immediate_remedial_actions)
        with st.container(border=True):
            st.markdown("**Crop-Care Recommendations**")
            render_bullet_list(report.crop_care_recommendations)
    with col_right:
        with st.container(border=True):
            st.markdown("**Preventive Measures**")
            render_bullet_list(report.preventive_measures)
        with st.container(border=True):
            st.markdown("**Monitoring Checklist (Next 7–14 Days)**")
            render_bullet_list(report.monitoring_checklist)

    with st.container(border=True):
        st.markdown("**Safe Treatment Options**")
        if report.safe_treatment_options:
            for idx, option in enumerate(report.safe_treatment_options, start=1):
                st.markdown(f"**{idx}. [{option.category}] {option.option_name}**")
                st.write(f"How to apply safely: {option.how_to_apply_safely}")
                st.caption(f"Safety & label note: {option.safety_and_label_note}")
                if idx < len(report.safe_treatment_options):
                    st.divider()
        else:
            st.write("No specific treatment recommended at this time.")

    with st.container(border=True):
        st.markdown("**Chemical Treatment Guidance (No Dosages Invented)**")
        st.warning(report.chemical_treatment_guidance)
        st.markdown("**Safety Precautions**")
        render_bullet_list(report.safety_precautions)

    with st.container(border=True):
        st.markdown("**When to Consult a Local Agricultural Expert**")
        st.write(report.when_to_consult_local_expert)

    if report.follow_up_photo_tips:
        with st.container(border=True):
            st.markdown("**Follow-Up Photo Tips**")
            render_bullet_list(report.follow_up_photo_tips)


def render_combined_report_section(result: AgriDoctorResult, image_bytes: bytes | None) -> None:
    """Render the unified farmer advisory combining both agents' findings."""
    pathologist = result.pathologist_report
    officer = result.extension_officer_report

    st.subheader(officer.advisory_title)

    col_img, col_summary = st.columns([1, 2])
    with col_img:
        if image_bytes:
            display_img = Image.open(BytesIO(image_bytes))
            st.image(
                display_img,
                caption=st.session_state.get("last_image_caption", "Uploaded Crop Image"),
                **IMAGE_STRETCH_KW,
            )
    with col_summary:
        with st.container(border=True):
            st.markdown("**Disease Diagnosis (Pathologist Agent)**")
            st.write(f"**Crop:** {pathologist.crop_identified}")
            st.write(f"**Health Status:** {pathologist.health_status}")
            st.write(f"**Suspected Issue:** {pathologist.suspected_disease}")
            st.write(f"**Confidence:** {pathologist.confidence_level}")
            st.write(officer.greeting_and_plain_summary)

        with st.container(border=True):
            st.markdown("**Observed Symptoms**")
            render_bullet_list(pathologist.observed_symptoms, "No clear symptoms recorded.")

    if not pathologist.is_image_sufficient:
        with st.container(border=True):
            st.warning(
                "No disease treatment is recommended yet because the uploaded photo was unclear or insufficient."
            )
            st.markdown("**Photo Retake Guidance**")
            render_bullet_list(
                pathologist.image_retake_guidance or officer.follow_up_photo_tips
            )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**Immediate Remedial Actions**")
            render_bullet_list(officer.immediate_remedial_actions)
        with st.container(border=True):
            st.markdown("**Crop-Care Recommendations**")
            render_bullet_list(officer.crop_care_recommendations)
    with col_b:
        with st.container(border=True):
            st.markdown("**Prevention Tips**")
            render_bullet_list(officer.preventive_measures)
        with st.container(border=True):
            st.markdown("**Safety Precautions**")
            render_bullet_list(officer.safety_precautions)

    with st.container(border=True):
        st.markdown("**Safe Treatment & Chemical Guidance**")
        if officer.safe_treatment_options:
            for option in officer.safe_treatment_options:
                st.markdown(
                    f"- **[{option.category}] {option.option_name}:** {option.how_to_apply_safely} "
                    f"*(Note: {option.safety_and_label_note})*"
                )
        st.caption(officer.chemical_treatment_guidance)

    with st.container(border=True):
        st.markdown("**Next Steps & Local Expert Support**")
        st.write(officer.when_to_consult_local_expert)

    with st.expander("Preview Full Downloadable Text Report"):
        st.text(result.combined_text_report)


def render_handoff_trace_section(result: AgriDoctorResult) -> None:
    """Display transparent proof of genuine multi-agent collaboration."""
    meta = result.metadata
    st.subheader("Multi-Agent Workflow & Handoff Trace")
    st.write(
        "Agri Doctor executed two separate AI agents in sequence. The structured JSON diagnostic "
        "report produced by the **Pathologist Agent** was passed directly into the prompt of the "
        "**Extension Officer Agent** to generate the farmer advisory."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Pathologist Runtime", f"{meta.pathologist_duration_sec:.2f} s")
    m2.metric("Extension Officer Runtime", f"{meta.extension_officer_duration_sec:.2f} s")
    m3.metric(
        "Total Agent Runtime",
        f"{meta.pathologist_duration_sec + meta.extension_officer_duration_sec:.2f} s",
    )

    with st.container(border=True):
        st.markdown("**Run Details**")
        st.write(f"- **Timestamp (UTC):** {meta.timestamp_utc}")
        st.write(f"- **Agent 1 (Pathologist) Model:** `{meta.pathologist_model}`")
        st.write(f"- **Agent 2 (Extension Officer) Model:** `{meta.extension_officer_model}`")
        st.write(f"- **Advisory Language:** {meta.language}")
        st.write(f"- **Uploaded Image:** {meta.image_filename} ({meta.image_dimensions}, {meta.image_format})")
        st.write(f"- **Crop Context Hint:** {meta.crop_hint or 'Auto-detected from image'}")
        st.write(f"- **Region Context Hint:** {meta.region_hint or 'Not specified'}")

    with st.expander("View Exact Handoff Payload (Pathologist Agent -> Extension Officer Agent)", expanded=True):
        try:
            st.json(json.loads(result.handoff_payload_json))
        except json.JSONDecodeError:
            st.code(result.handoff_payload_json, language="json")


def run_multi_agent_diagnosis(
    uploaded_bytes: bytes,
    filename: str,
    settings: dict[str, str],
) -> None:
    """Execute the sequential two-agent diagnosis workflow with progress indicators."""
    progress = st.progress(0, text="Starting Agri Doctor multi-agent workflow...")

    with st.status("Running Agri Doctor diagnosis...", expanded=True) as status:
        try:
            # Stage 1: Validate image and initialize Gemini client
            status.write("Step 1/4: Validating uploaded crop image and initializing Gemini API client...")
            normalized_bytes, mime_type, display_image = validate_and_prepare_image(
                uploaded_bytes, filename
            )
            client = create_gemini_client(settings["api_key"])
            dimensions = f"{display_image.width}x{display_image.height}px"
            image_format = "JPEG" if mime_type == "image/jpeg" else "PNG"
            progress.progress(20, text="Image validated. Handing image to Pathologist Agent...")

            # Stage 2: Agent 1 - Pathologist Agent (Vision LLM)
            status.write(
                f"Step 2/4: Pathologist Agent (`{settings['vision_model']}`) is examining the image..."
            )
            pathologist = PathologistAgent(
                client=client, model_name=settings["vision_model"]
            )
            pathologist_report, pathologist_duration = pathologist.diagnose(
                image_bytes=normalized_bytes,
                mime_type=mime_type,
                crop_hint=settings["crop_hint"],
                region_hint=settings["region_hint"],
                image_dimensions=dimensions,
            )
            handoff_json = build_handoff_payload(pathologist_report)
            progress.progress(
                60,
                text="Pathologist report complete. Passing findings to Extension Officer Agent...",
            )

            # Stage 3: Agent 2 - Extension Officer Agent (Text LLM)
            status.write(
                f"Step 3/4: Passing Pathologist diagnostic report to Extension Officer Agent (`{settings['text_model']}`)..."
            )
            extension_officer = ExtensionOfficerAgent(
                client=client, model_name=settings["text_model"]
            )
            officer_report, verified_handoff_json, officer_duration = (
                extension_officer.create_advisory(
                    pathologist_report=pathologist_report,
                    language=settings["language"],
                    region_hint=settings["region_hint"],
                    handoff_payload_json=handoff_json,
                )
            )
            progress.progress(85, text="Advisory prepared. Building final combined report...")

            # Stage 4: Build combined text report & store in session state
            status.write("Step 4/4: Combining Pathologist and Extension Officer outputs...")
            metadata = WorkflowMetadata(
                timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                pathologist_model=settings["vision_model"],
                extension_officer_model=settings["text_model"],
                language=settings["language"],
                crop_hint=settings["crop_hint"].strip(),
                region_hint=settings["region_hint"].strip(),
                image_filename=filename,
                image_dimensions=dimensions,
                image_format=image_format,
                pathologist_duration_sec=pathologist_duration,
                extension_officer_duration_sec=officer_duration,
            )
            combined_text = build_combined_text_report(
                pathologist=pathologist_report,
                extension_officer=officer_report,
                metadata=metadata,
            )

            result = AgriDoctorResult(
                pathologist_report=pathologist_report,
                handoff_payload_json=verified_handoff_json,
                extension_officer_report=officer_report,
                metadata=metadata,
                combined_text_report=combined_text,
            )

            st.session_state["last_result"] = result
            st.session_state["last_image_bytes"] = normalized_bytes
            st.session_state["last_image_caption"] = f"{filename} ({dimensions})"

            progress.progress(100, text="Diagnosis and farmer advisory complete!")
            status.update(label="Multi-agent diagnosis complete", state="complete", expanded=False)
        except AgriDoctorError as exc:
            progress.empty()
            status.update(label="Diagnosis could not be completed", state="error", expanded=True)
            st.error(str(exc))
        except Exception as exc:
            progress.empty()
            status.update(label="Unexpected error during diagnosis", state="error", expanded=True)
            st.error(f"An unexpected error occurred: {exc}")


def main() -> None:
    """Entry point for the Agri Doctor Streamlit application."""
    init_session_state()
    settings = render_sidebar()

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)
    render_workflow_overview()
    st.divider()

    st.subheader("Upload Crop or Plant-Leaf Image")
    uploaded_file = st.file_uploader(
        "Choose a clear photo of the crop or leaf (JPG, JPEG, or PNG)",
        type=SUPPORTED_IMAGE_TYPES,
        help=f"Maximum file size: {MAX_IMAGE_SIZE_MB} MB. Natural daylight close-ups work best.",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        col_preview, col_controls = st.columns([1, 1])

        with col_preview:
            try:
                preview_img = Image.open(BytesIO(raw_bytes))
                st.image(
                    preview_img,
                    caption=f"Uploaded: {uploaded_file.name} ({preview_img.width}x{preview_img.height}px)",
                    **IMAGE_STRETCH_KW,
                )
                if (
                    preview_img.width < MIN_RECOMMENDED_DIMENSION_PX
                    or preview_img.height < MIN_RECOMMENDED_DIMENSION_PX
                ):
                    st.warning(
                        f"This image resolution is low ({preview_img.width}x{preview_img.height}px). "
                        "A sharper, closer photo will help the Pathologist Agent diagnose more accurately."
                    )
            except Exception:
                st.error(
                    "Unable to preview this file. Please upload a valid JPG, JPEG, or PNG image."
                )

        with col_controls:
            with st.container(border=True):
                st.markdown("**Ready for Multi-Agent Analysis**")
                st.write(f"- **File:** {uploaded_file.name}")
                st.write(f"- **Size:** {len(raw_bytes) / 1024:.1f} KB")
                st.write(f"- **Agent 1 (Pathologist):** `{settings['vision_model']}`")
                st.write(f"- **Agent 2 (Extension Officer):** `{settings['text_model']}`")
                st.write(f"- **Language:** {settings['language']}")

                diagnose_clicked = st.button(
                    "Diagnose Crop",
                    type="primary",
                    **BUTTON_STRETCH_KW,
                )

                if st.session_state.get("last_result") is not None:
                    if st.button("Clear Previous Results", **BUTTON_STRETCH_KW):
                        st.session_state["last_result"] = None
                        st.session_state["last_image_bytes"] = None
                        st.session_state["last_image_caption"] = ""
                        st.rerun()

            if diagnose_clicked:
                if not settings["api_key"].strip():
                    st.error(
                        "Please enter your Gemini API key in the sidebar before clicking Diagnose Crop."
                    )
                else:
                    run_multi_agent_diagnosis(
                        uploaded_bytes=raw_bytes,
                        filename=uploaded_file.name,
                        settings=settings,
                    )
    else:
        st.info(
            "Upload a JPG, JPEG, or PNG photo of a crop or plant leaf above, enter your Gemini API key "
            "in the sidebar, and click Diagnose Crop."
        )
        if st.session_state.get("last_result") is not None:
            if st.button("Clear Previous Results"):
                st.session_state["last_result"] = None
                st.session_state["last_image_bytes"] = None
                st.session_state["last_image_caption"] = ""
                st.rerun()

    result: AgriDoctorResult | None = st.session_state.get("last_result")
    if result is not None:
        st.divider()
        pathologist = result.pathologist_report
        officer = result.extension_officer_report

        st.header("Diagnosis & Advisory Results")

        if not pathologist.is_image_sufficient:
            st.warning(
                "The Pathologist Agent could not reliably diagnose this photo. "
                "Please upload a clearer, closer image instead of treating blindly."
            )
        elif pathologist.health_status == "Healthy":
            st.success("No obvious crop disease was detected in the uploaded image.")
        elif officer.urgency_level == "High":
            st.warning(
                f"Action Needed ({officer.urgency_level} Urgency): Suspected {pathologist.suspected_disease}."
            )
        else:
            st.info(
                f"Suspected Condition: {pathologist.suspected_disease} (Confidence: {pathologist.confidence_level})."
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Crop Identified", pathologist.crop_identified)
        k2.metric("Health Status", pathologist.health_status)
        k3.metric("Confidence Level", pathologist.confidence_level)
        k4.metric("Advisory Urgency", officer.urgency_level)

        timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        download_filename = f"agri_doctor_advisory_{timestamp_slug}.txt"
        st.download_button(
            label="Download Final Advisory (.txt)",
            data=result.combined_text_report,
            file_name=download_filename,
            mime="text/plain",
            type="primary",
        )

        tab_final, tab_pathologist, tab_officer, tab_handoff = st.tabs(
            [
                "Combined Final Report",
                "Pathologist Agent",
                "Extension Officer Agent",
                "Agent Handoff & Workflow",
            ]
        )

        with tab_final:
            render_combined_report_section(result, st.session_state.get("last_image_bytes"))

        with tab_pathologist:
            render_pathologist_section(pathologist)

        with tab_officer:
            render_extension_officer_section(officer)

        with tab_handoff:
            render_handoff_trace_section(result)

    st.divider()
    st.caption(
        "Disclaimer: Agri Doctor is an AI decision-support tool powered by the Google Gemini API. "
        "It does not replace professional agronomists or laboratory testing. Never invent or guess "
        "pesticide dosages; always follow local agricultural guidelines and registered product labels."
    )


if __name__ == "__main__":
    main()
