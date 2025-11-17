# task_3_code.py
# Final, polished, stable version for GLR Template Filling

import os
import io
import json
import requests
import streamlit as st
import pdfplumber
import docx
import re
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()

st.set_page_config(layout="centered", page_title="GLR Template Filler")


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

if not OPENROUTER_API_KEY:
    st.warning("No OPENROUTER_API_KEY env var found. Paste key below.")


# --------------------------------------------------------
# PDF TEXT EXTRACTION
# --------------------------------------------------------
def extract_text_from_pdfs(uploaded_files):
    texts = []
    for up in uploaded_files:
        up.seek(0)
        with pdfplumber.open(io.BytesIO(up.read())) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
    return "\n\n".join(texts)


# --------------------------------------------------------
# PLACEHOLDER EXTRACTION FROM DOCX
# --------------------------------------------------------
def extract_placeholders_from_docx(template_bytes):
    doc = docx.Document(io.BytesIO(template_bytes))
    placeholders = set()

    pattern = r"\[([A-Z0-9_]+)\]"

    def scan(text):
        for match in re.findall(pattern, text):
            placeholders.add(match)

    # paragraphs
    for p in doc.paragraphs:
        scan("".join(run.text for run in p.runs))

    # tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    scan("".join(run.text for run in p.runs))

    return sorted(placeholders)


# --------------------------------------------------------
# LLM CALL FOR FIELD MAPPING
# --------------------------------------------------------
def call_llm_for_mapping(placeholders, extracted_text, api_key_override=""):
    key = api_key_override or OPENROUTER_API_KEY
    if not key:
        raise RuntimeError("No API key available for LLM call.")

    prompt = f"""
    You are an expert insurance claims extraction system.

    Your goal is to fill values for the following placeholder fields
    based SOLELY on the provided photo report text.

    FIELDS TO FILL:
    {json.dumps(placeholders, indent=2)}

    RULES:
    1. Extract only information that is explicitly stated in the photo report.
    2. If a field cannot be determined with certainty, return "".
    3. For addresses:
    - The INSURED_H_* fields must refer to the dwelling / risk address.
    - IGNORE corporate addresses such as:
            • Alacrity Solutions
            • USAA Service Provider addresses
            • PO BOX mailing addresses
    - Accept only addresses tied to headings such as "Risk address", 
        "Insured property", "Dwelling", "Home", "Location".
    4. For dates:
    - DATE_LOSS = "Date of Loss", "DOL", "Loss Date"
    - DATE_INSPECTED = explicitly marked on photo sheets
    - DATE_RECEIVED = assignment / document reception date (only if labeled)
    5. For TOL_CODE:
    - Identify if cause of loss is wind, hail, hurricane, fire, water, flood, etc.
    - If multiple types appear, choose the primary or dominant one.
    - If cannot determine, return "".
    6. MORTGAGEE and MORTGAGE_CO:
    - Only extract if explicitly tied to the insured, not office header text.
    7. INSURED_NAME:
    - Extract from "Insured:", "Policyholder:", "Member:", or photo sheet headers.

    IMPORTANT:
    - Do NOT hallucinate missing data.
    - Do NOT create new fields.
    - Return valid JSON ONLY.

    PHOTO REPORT TEXT:
    {extracted_text}

    JSON ONLY:
    """


    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 800
    }

    r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()

    # extract response string
    if "choices" in data:
        content = data["choices"][0]["message"]["content"]
    else:
        content = json.dumps(data)

    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise RuntimeError(f"Could not parse JSON from LLM:\n{text}")

    return json.loads(text[start:end+1])


# --------------------------------------------------------
# CLEAN + REPLACE PLACEHOLDERS IN DOCX
# --------------------------------------------------------
def fill_docx_with_mapping(template_bytes, mapping):
    doc = docx.Document(io.BytesIO(template_bytes))

    def clean_line(text):
        text = text.replace(" ,", " ")
        text = text.replace(", ,", ",")
        text = text.replace(",,", ",")
        text = text.replace("  ", " ")
        return text.strip(" ,").strip()

    def replace_in_paragraph(paragraph):
        full_text = "".join(run.text for run in paragraph.runs)

        # Replace placeholders
        for key, value in mapping.items():
            placeholder = f"[{key}]"
            full_text = full_text.replace(placeholder, value or "")

        # Clean
        cleaned = clean_line(full_text)

        if cleaned.strip() == "":
            paragraph.clear()
            return

        # Remove all runs
        for run in paragraph.runs:
            p_el = run._element
            p_el.getparent().remove(p_el)

        paragraph.add_run(cleaned)

    # paragraphs
    for p in doc.paragraphs:
        replace_in_paragraph(p)

    # tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    replace_in_paragraph(p)

    # save
    out_stream = io.BytesIO()
    doc.save(out_stream)
    out_stream.seek(0)
    return out_stream.read()


# --------------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------------
st.title("GLR: Insurance Template Filler")

with st.form("upload_form"):
    key_input = st.text_input("Paste API Key (optional)", type="password")
    template_file = st.file_uploader("Upload .docx Template", type=["docx"])
    pdf_files = st.file_uploader("Upload Photo Report PDFs", type=["pdf"], accept_multiple_files=True)
    submit = st.form_submit_button("Generate GLR")

if submit:
    if not template_file or not pdf_files:
        st.error("Upload both template and PDFs.")
    else:
        try:
            # Extract text
            with st.spinner("Extracting PDF text..."):
                extracted_text = extract_text_from_pdfs(pdf_files)
            st.text_area("Extracted PDF Text (Preview)", extracted_text[:4000], height=200)

            # Extract placeholders
            template_bytes = template_file.getvalue()
            placeholders = extract_placeholders_from_docx(template_bytes)
            st.success("Detected Placeholders:")
            st.json(placeholders)

            # LLM mapping
            st.info("Calling LLM to fill placeholder values...")
            mapping = call_llm_for_mapping(placeholders, extracted_text, api_key_override=key_input.strip())
            st.success("LLM Mapping:")
            st.json(mapping)

            # Fill DOCX
            filled_bytes = fill_docx_with_mapping(template_bytes, mapping)
            out_name = f"filled_{Path(template_file.name).stem}.docx"

            st.download_button(
                "Download Filled DOCX",
                filled_bytes,
                file_name=out_name,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )

            # Save to output folder
            os.makedirs("task_3_output", exist_ok=True)
            with open(os.path.join("task_3_output", out_name), "wb") as f:
                f.write(filled_bytes)

            st.success(f"Saved to task_3_output/{out_name}")

        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)
