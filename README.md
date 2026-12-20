# Agri Doctor

Agri Doctor is a pure Python and Streamlit multi-agent web application powered by the **Google Gemini API**. It analyzes uploaded crop or plant-leaf photos using two collaborating AI agents:

1. **Pathologist Agent (`agents/pathologist.py`)**
   - Uses a Gemini vision-capable LLM to inspect uploaded JPG, JPEG, or PNG images.
   - Identifies crop type, health status, suspected disease, visible symptoms, potential causes, confidence level, and possible alternative diagnoses.
   - Requests a clearer photo instead of guessing when an image is blurry, dark, obstructed, non-plant, or insufficient for diagnosis.
   - Writes a structured diagnostic report and handoff memo for the Extension Officer Agent.

2. **Extension Officer Agent (`agents/extension_officer.py`)**
   - Directly receives the Pathologist Agent's serialized JSON diagnostic report and handoff memo.
   - Uses a Gemini text LLM to generate a simple, farmer-friendly advisory in the chosen language.
   - Covers immediate remedial actions, preventive measures, crop-care recommendations, safe treatment options, safety precautions, a 7–14 day monitoring checklist, and when to consult a local agricultural expert.
   - Never invents pesticide dosages; recommends chemical treatments only when appropriate and directs farmers to local agricultural guidelines and registered product labels.

## Pure Streamlit Interface
- Built strictly with Python and native Streamlit widgets (no custom HTML, CSS, or JavaScript).
- Includes a secure password-type Gemini API key field in the sidebar, optional live model discovery, image uploader, `Diagnose Crop` button, live progress bar and status tracker, clear error messages, tabbed outputs for both agents + combined final report + handoff trace, and a `.txt` download button for the final advisory.

## Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

1. Open the local Streamlit URL shown in your terminal.
2. Enter your Gemini API key (from Google AI Studio) in the sidebar.
3. Optionally click **Load Available Models** to choose from active Gemini models enabled for your key.
4. Upload a clear crop or plant-leaf photo (JPG, JPEG, or PNG) and click **Diagnose Crop**.
5. Review all tabs and download the combined advisory as a `.txt` file.

## Project Structure

```text
AgriDoctor_Gravity/
├── app.py                   # Pure Streamlit UI and workflow orchestration
├── config.py                # Constants, default models, and agent instructions
├── models.py                # Pydantic schemas for structured multi-agent handoff
├── agents/
│   ├── __init__.py
│   ├── pathologist.py       # Agent 1: Vision-based crop disease diagnosis
│   └── extension_officer.py # Agent 2: Farmer-friendly advisory generation
├── services/
│   ├── __init__.py
│   ├── gemini_client.py     # Client init, model discovery, image validation, error formatting
│   └── report_builder.py    # Combined plain-text advisory generator
└── requirements.txt
```

## Safety & Disclaimer
Agri Doctor provides visual AI decision support only and does not replace professional agronomists or laboratory diagnostics. Always verify suspect diseases with a local agricultural extension office and follow registered product labels and local regulations before applying any crop protection product.
