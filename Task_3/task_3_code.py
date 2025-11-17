"""
task_3_code.py
Streamlit app to:
 - Upload a .docx template with placeholders like {FIELD_NAME}
 - Upload 1..N photo-report PDFs
 - Extract text from PDFs, call an LLM to map template fields -> values (JSON),
   and fill template with those values.
 - Allow download of filled docx.

Run:
  streamlit run task_3_code.py

Notes:
 - Set environment variable OPENROUTER_API_KEY or replace access in code.
 - The LLM prompt asks for JSON ONLY; code parses the JSON.
 - This is a pragmatic pipeline; tweak prompt for better extraction accuracy.
"""

import os
import io
import json
import tempfile
import requests
import streamlit as st
import pdfplumber
import docx
from typing import Dict, Any
from pathlib import Path

st.set_page_config(layout="centered", page_title="GLR Template Filler")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

if not OPENROUTER_API_KEY:
    st.warning("Set OPENROUTER_API_KEY env variable for LLM calls (or paste API key in the input below).")

def extract_text_from_pdfs(uploaded_files) -> str:
    texts = []
    for up in uploaded_files:
        # streamlit's UploadedFile behaves like file-like object
        with pdfplumber.open(io.BytesIO(up.read())) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
    return "\n\n".join(texts)

def read_template_fields(docx_bytes) -> str:
    # return template text (for LLM prompt); also used to preserve docx for filling
    tmp = docx.Document(io.BytesIO(docx_bytes))
    paragraphs = [p.text for p in tmp.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)

def call_llm_for_mapping(template_text: str, extracted_text: str, api_key_override: str = "") -> Dict[str, Any]:
    key = api_key_override or OPENROUTER_API_KEY
    if not key:
        raise RuntimeError("No API key provided for LLM call.")

    prompt = f"""
You are an information-extraction assistant. Input contains:
1) Template paragraphs containing placeholders in the format {{FIELD_NAME}}.
2) Extracted text from photo reports.

Return a single JSON object (and ONLY the JSON) that maps each FIELD_NAME to a short value (string).
- If a field cannot be found, return an empty string for that field.
- Keys must be valid JSON keys (no surrounding braces).
- Example output:
{{"INSURED_NAME": "Ram Kumar", "TOTAL_COST": "₹12,345", "DATE": "2025-06-01"}}

Template:
{template_text}

Extracted Text:
{extracted_text}

Return JSON only.
"""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",  # replace with a model available to you, or keep as-is
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 800
    }

    # Use OpenRouter-style endpoint (check your provider docs if different)
    r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()

    # Extract assistant text: handle different API response shapes robustly
    content = None
    if "choices" in data and len(data["choices"]) > 0:
        # OpenAI-like style
        content = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text")
    elif "response" in data:
        content = data["response"]
    else:
        content = json.dumps(data)

    # Try to parse JSON directly from content
    text = content.strip()
    # If there is surrounding text, attempt to find JSON substring
    try:
        # find first "{" and last "}"
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            candidate = text[start:end+1]
            parsed = json.loads(candidate)
            return parsed
        else:
            # as fallback, try direct json loads
            parsed = json.loads(text)
            return parsed
    except Exception as e:
        # give diagnostic info
        raise RuntimeError(f"Failed to parse JSON from LLM response. Raw response:\n{text}\n\nError: {e}")

def fill_docx_with_mapping(template_bytes: bytes, mapping: Dict[str, Any]) -> bytes:
    doc = docx.Document(io.BytesIO(template_bytes))
    # Replace placeholders in paragraphs
    for p in doc.paragraphs:
        inline = p.runs
        full_text = "".join([r.text for r in inline])
        new_text = full_text
        for k, v in mapping.items():
            placeholder = "{" + k + "}"
            new_text = new_text.replace(placeholder, str(v))
        if new_text != full_text:
            # remove all runs and replace with single run to preserve simple formatting
            for i in range(len(inline)-1, -1, -1):
                p._element.remove(inline[i]._element)
            p.add_run(new_text)

    # Also replace inside tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    inline = p.runs
                    full_text = "".join([r.text for r in inline])
                    new_text = full_text
                    for k, v in mapping.items():
                        placeholder = "{" + k + "}"
                        new_text = new_text.replace(placeholder, str(v))
                    if new_text != full_text:
                        for i in range(len(inline)-1, -1, -1):
                            p._element.remove(inline[i]._element)
                        p.add_run(new_text)

    out_stream = io.BytesIO()
    doc.save(out_stream)
    out_stream.seek(0)
    return out_stream.read()

st.title("GLR: Insurance Template Filler (Streamlit)")

st.markdown("Upload a `.docx` template with placeholders like `{FIELD_NAME}`, and one or more PDF photo reports. The app will ask an LLM to extract values and fill the template.")

with st.form("input_form"):
    key_input = st.text_input("Optional: paste OPENROUTER API key (overrides env var)", type="password")
    template_file = st.file_uploader("Upload .docx template", type=["docx"])
    pdf_files = st.file_uploader("Upload photo report PDFs (multiple allowed)", type=["pdf"], accept_multiple_files=True)
    submit = st.form_submit_button("Generate filled document")

if submit:
    if not template_file or not pdf_files:
        st.error("Please upload a .docx template and at least one PDF.")
    else:
        try:
            with st.spinner("Extracting text from PDFs..."):
                # reset pointers in uploaded files
                for p in pdf_files:
                    p.seek(0)
                extracted_text = extract_text_from_pdfs(pdf_files)
            st.text_area("Extracted Text (preview)", extracted_text[:4000], height=200)

            template_bytes = template_file.getvalue()
            template_text = read_template_fields(template_bytes)
            st.text_area("Template preview", template_text[:2000], height=150)

            st.info("Calling LLM to produce field->value mapping (JSON). This may take a few seconds.")
            mapping = call_llm_for_mapping(template_text, extracted_text, api_key_override=key_input.strip())
            st.success("Mapping received from LLM (preview):")
            st.json(mapping)

            filled_bytes = fill_docx_with_mapping(template_bytes, mapping)
            out_name = f"filled_{Path(template_file.name).stem}.docx"
            st.download_button("Download filled document", filled_bytes, file_name=out_name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            # Save output to task_3_output for submission convenience
            os.makedirs("task_3_output", exist_ok=True)
            with open(os.path.join("task_3_output", out_name), "wb") as f:
                f.write(filled_bytes)
            st.success(f"Saved to task_3_output/{out_name}")
        except Exception as e:
            st.error(f"Error during generation: {e}")
            st.exception(e)
