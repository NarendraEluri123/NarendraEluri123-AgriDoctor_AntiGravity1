"""Plain-text report formatter for combined Agri Doctor advisories."""

from models import ExtensionOfficerReport, PathologistReport, WorkflowMetadata


def _format_bullets(items: list[str], empty_text: str = "None reported.") -> str:
    if not items:
        return f"  - {empty_text}"
    return "\n".join(f"  - {item}" for item in items)


def build_combined_text_report(
    pathologist: PathologistReport,
    extension_officer: ExtensionOfficerReport,
    metadata: WorkflowMetadata,
) -> str:
    """Combine both agents' outputs into a clear, downloadable plain-text report."""
    divider = "=" * 72
    sub_divider = "-" * 72

    lines: list[str] = [
        divider,
        "AGRI DOCTOR - CROP DISEASE DIAGNOSIS & FARMER ADVISORY REPORT",
        divider,
        f"Generated (UTC):         {metadata.timestamp_utc}",
        f"Image File:              {metadata.image_filename} ({metadata.image_dimensions}, {metadata.image_format})",
        f"Crop Context Provided:   {metadata.crop_hint or 'Auto-detected from image'}",
        f"Region Context Provided: {metadata.region_hint or 'Not specified'}",
        f"Advisory Language:       {metadata.language}",
        f"Pathologist Model:       {metadata.pathologist_model} ({metadata.pathologist_duration_sec:.2f}s)",
        f"Extension Officer Model: {metadata.extension_officer_model} ({metadata.extension_officer_duration_sec:.2f}s)",
        "",
        sub_divider,
        "AGENT 1: PATHOLOGIST AGENT - DIAGNOSTIC REPORT",
        sub_divider,
        f"Image Sufficient:        {'Yes' if pathologist.is_image_sufficient else 'No - Clearer image needed'}",
        f"Crop Identified:         {pathologist.crop_identified}",
        f"Health Status:           {pathologist.health_status}",
        f"Suspected Disease/Issue: {pathologist.suspected_disease}",
        f"Confidence Level:        {pathologist.confidence_level}",
        f"Confidence Note:         {pathologist.confidence_score_note}",
        f"Expert Verification:     {'Recommended' if pathologist.requires_expert_verification else 'Optional routine monitoring'}",
        "",
        "Pathologist Summary:",
        f"  {pathologist.pathologist_summary}",
        "",
    ]

    if not pathologist.is_image_sufficient:
        lines.extend(
            [
                "Image Quality Issue:",
                f"  {pathologist.image_quality_issue or 'The image did not show enough detail for a reliable diagnosis.'}",
                "",
                "How to Take a Clearer Photo:",
                _format_bullets(pathologist.image_retake_guidance, "Please upload a well-lit close-up photo of the leaf."),
                "",
            ]
        )

    lines.extend(
        [
            "Observed Symptoms:",
            _format_bullets(pathologist.observed_symptoms, "No clear symptoms recorded."),
            "",
            "Potential Causes:",
            _format_bullets(pathologist.potential_causes, "Cannot be determined from this image."),
            "",
            "Possible Alternative Diagnoses:",
        ]
    )

    if pathologist.alternative_diagnoses:
        for alt in pathologist.alternative_diagnoses:
            lines.append(f"  - {alt.condition_name} ({alt.likelihood}): {alt.reasoning}")
    else:
        lines.append("  - None listed.")

    lines.extend(
        [
            "",
            "Handoff Memo to Extension Officer Agent:",
            f"  {pathologist.notes_for_extension_officer}",
            "",
            sub_divider,
            "AGENT 2: EXTENSION OFFICER AGENT - FARMER ADVISORY",
            sub_divider,
            f"Advisory Title:          {extension_officer.advisory_title}",
            f"Urgency Level:           {extension_officer.urgency_level}",
            "",
            "Acknowledgment of Pathologist Findings:",
            f"  {extension_officer.acknowledgment_of_pathologist_findings}",
            "",
            "Plain-Language Summary:",
            f"  {extension_officer.greeting_and_plain_summary}",
            "",
            "Immediate Remedial Actions:",
            _format_bullets(extension_officer.immediate_remedial_actions, "Follow photo-retake steps below."),
            "",
            "Preventive Measures:",
            _format_bullets(extension_officer.preventive_measures, "Continue routine field sanitation and monitoring."),
            "",
            "Crop-Care Recommendations:",
            _format_bullets(extension_officer.crop_care_recommendations, "Maintain balanced watering, sunlight, and airflow."),
            "",
            "Safe Treatment Options:",
        ]
    )

    if extension_officer.safe_treatment_options:
        for idx, option in enumerate(extension_officer.safe_treatment_options, start=1):
            lines.extend(
                [
                    f"  {idx}. [{option.category}] {option.option_name}",
                    f"     Guidance: {option.how_to_apply_safely}",
                    f"     Safety/Label Note: {option.safety_and_label_note}",
                ]
            )
    else:
        lines.append("  - No specific treatment recommended at this time.")

    lines.extend(
        [
            "",
            "Chemical Treatment Guidance (No Dosages Invented):",
            f"  {extension_officer.chemical_treatment_guidance}",
            "",
            "Safety Precautions:",
            _format_bullets(extension_officer.safety_precautions, "Always follow product label directions and wear protective gear."),
            "",
            "Monitoring Checklist (Next 7-14 Days):",
            _format_bullets(extension_officer.monitoring_checklist, "Check new leaves regularly for changes."),
            "",
            "When to Consult a Local Agricultural Expert:",
            f"  {extension_officer.when_to_consult_local_expert}",
        ]
    )

    if extension_officer.follow_up_photo_tips:
        lines.extend(
            [
                "",
                "Follow-Up Photo Tips:",
                _format_bullets(extension_officer.follow_up_photo_tips),
            ]
        )

    lines.extend(
        [
            "",
            divider,
            "DISCLAIMER",
            divider,
            "Agri Doctor is an AI decision-support tool based on visual image analysis.",
            "It does not replace an in-person inspection or laboratory diagnosis by a",
            "qualified agronomist or local agricultural extension office. Never guess or",
            "improvise pesticide dosages; always follow local agricultural guidelines",
            "and registered product labels.",
            divider,
        ]
    )

    return "\n".join(lines)
