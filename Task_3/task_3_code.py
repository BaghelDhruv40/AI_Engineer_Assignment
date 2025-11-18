import streamlit as st
import requests
import json
from docx import Document
import fitz  # PyMuPDF
import re
from pathlib import Path
import io
import pandas as pd
import zipfile
import os
from dotenv import load_dotenv
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="Universal Insurance Template Auto-Fill",
    page_icon="📄",
    layout="wide"
)

def extract_text_from_pdf(pdf_file):
    """Extract text from PDF file using PyMuPDF."""
    try:
        # Reset file pointer
        pdf_file.seek(0)
        pdf_bytes = pdf_file.read()
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        text = ""
        for page_num in range(pdf_document.page_count):
            page = pdf_document[page_num]
            text += page.get_text()
        
        pdf_document.close()
        return text.strip()
    except Exception as e:
        st.error(f"Error extracting text from PDF {pdf_file.name}: {str(e)}")
        return ""

def is_valid_docx(file_bytes):
    """Check if the file is a valid DOCX (which is a zip file)."""
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
            return 'word/document.xml' in z.namelist()
    except:
        return False

def extract_template_fields(docx_file):
    """Extract placeholder fields from DOCX template with robust error handling."""
    try:
        # Reset file pointer and read bytes
        docx_file.seek(0)
        template_bytes = docx_file.read()
        
        # Validate DOCX file
        if not is_valid_docx(template_bytes):
            st.error("❌ Invalid DOCX file. Please upload a valid Microsoft Word document.")
            return None, None, None
        
        # Try to open with python-docx
        try:
            doc = Document(io.BytesIO(template_bytes))
        except Exception as e:
            st.error(f"❌ Error opening DOCX file: {str(e)}")
            return None, None, None
        
        placeholders = set()
        
        # Comprehensive pattern matching
        patterns = [
            r'\[([A-Z0-9_]+)\]',        # [FIELD_NAME]
            r'\{\{([A-Z0-9_]+)\}\}',    # {{FIELD_NAME}}
            r'\{([A-Z0-9_]+)\}',        # {FIELD_NAME}
            r'\[XM8_([A-Z0-9_]+)\]',    # [XM8_FIELD_NAME]
        ]
        
        def scan_text(text):
            """Scan text for placeholders using all patterns."""
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    if pattern == r'\[XM8_([A-Z0-9_]+)\]':
                        placeholders.add(f"XM8_{match}")
                    else:
                        placeholders.add(match)
        
        # Scan paragraphs with error handling
        try:
            for paragraph in doc.paragraphs:
                full_text = ""
                for run in paragraph.runs:
                    full_text += run.text
                scan_text(full_text)
        except Exception as e:
            st.warning(f"Warning scanning paragraphs: {e}")
        
        # Scan tables with error handling
        try:
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for paragraph in cell.paragraphs:
                            full_text = ""
                            for run in paragraph.runs:
                                full_text += run.text
                            scan_text(full_text)
        except Exception as e:
            st.warning(f"Warning scanning tables: {e}")
        
        # Get template context
        template_context = []
        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                template_context.append(paragraph.text[:200])  # Limit length
        
        return sorted(list(placeholders)), "\n".join(template_context), template_bytes
        
    except Exception as e:
        st.error(f"❌ Error reading template: {str(e)}")
        return None, None, None

def call_llm_api(prompt, api_key="", model="deepseek/deepseek-chat"):
    """Call LLM API with improved error handling."""
    try:
        url = "https://openrouter.ai/api/v1/chat/completions"
        
        headers = {
            "Content-Type": "application/json",
        }
        
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            # Try without auth for free models
            headers["HTTP-Referer"] = "http://localhost:8501"
        
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.1,
            "max_tokens": 4000,
        }
        
        with st.spinner("🤖 AI processing (this may take 30-60 seconds)..."):
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            
            if response.status_code == 401:
                st.error("❌ API key required for this model. Please add your OpenRouter API key.")
                return None
            elif response.status_code == 429:
                st.error("❌ Rate limit exceeded. Please try again later.")
                return None
            
            response.raise_for_status()
        
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    except Exception as e:
        st.error(f"❌ LLM API Error: {str(e)}")
        return None

def extract_data_with_llm(photo_report_text, template_fields, template_context, api_key, model):
    """Use LLM to extract relevant data."""
    
    # Smart text processing
    max_length = 10000
    if len(photo_report_text) > max_length:
        first_part = photo_report_text[:max_length//2]
        last_part = photo_report_text[-max_length//2:]
        truncated = first_part + "\n\n... [CONTENT TRUNCATED] ...\n\n" + last_part
    else:
        truncated = photo_report_text
    
    # Determine template type
    has_xm8 = any("XM8" in field for field in template_fields)
    template_type = "WAYNE_ELEVATE" if has_xm8 else "USAA_GLR"
    
    prompt = f"""You are an expert insurance claims analyst. Extract information from photo inspection reports to fill insurance templates.

TEMPLATE TYPE: {template_type}
TEMPLATE FIELDS NEEDED:
{json.dumps(template_fields, indent=2)}

PHOTO REPORT CONTENT:
{truncated}

INSTRUCTIONS:
1. Extract ONLY information explicitly stated in the photo report
2. For missing information, use empty string ""
3. Be precise with names, addresses, dates, and numbers
4. Use MM/DD/YYYY format for dates
5. Focus on key information: claim numbers, insured names, addresses, dates, damage descriptions

COMMON FIELD MAPPINGS:
- DATE_LOSS / XM8_DATE_LOSS: Date of loss incident
- DATE_INSPECTED / XM8_DATE_INSPECTED: Inspection date  
- INSURED_NAME / XM8_INSURED_NAME: Policyholder name
- Address fields: Extract property address details
- Claim numbers: Look for claim numbers in the report
- Damage descriptions: Summarize key damage points

Return ONLY a JSON object with field names as keys and extracted values as strings.

EXAMPLE OUTPUT:
{{
  "XM8_CLAIM_NUM": "141761",
  "XM8_INSURED_NAME": "James Wade",
  "XM8_INSURED_P_STREET": "7061 Springfield Hills Dr.",
  "XM8_INSURED_P_CITY": "S. Holland",
  "XM8_INSURED_P_STATE": "OH",
  "XM8_INSURED_P_ZIP": "43528-8192",
  "XM8_DATE_LOSS": "12/02/2024",
  "XM8_DATE_INSPECTED": "12/02/2024"
}}

JSON OUTPUT:"""

    response = call_llm_api(prompt, api_key, model)
    
    if response:
        try:
            # Clean response
            cleaned_response = response.strip()
            
            # Remove markdown code blocks
            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response[7:]
            elif cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[3:]
            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]
            cleaned_response = cleaned_response.strip()
            
            # Parse JSON
            extracted_data = json.loads(cleaned_response)
            
            # Ensure all template fields are present
            for field in template_fields:
                if field not in extracted_data:
                    extracted_data[field] = ""
            
            return extracted_data
            
        except json.JSONDecodeError as e:
            st.error(f"❌ JSON parsing error: {e}")
            with st.expander("View Raw LLM Response"):
                st.text(response)
            return {}
    
    return {}

def fill_template_advanced(template_bytes, extracted_data):
    """Fill DOCX template with extracted data."""
    try:
        doc = Document(io.BytesIO(template_bytes))
        
        def replace_in_paragraph(paragraph):
            """Replace placeholders in a paragraph."""
            if not paragraph.text:
                return
                
            new_text = paragraph.text
            for field, value in extracted_data.items():
                placeholder = f"[{field}]"
                if placeholder in new_text:
                    new_text = new_text.replace(placeholder, str(value))
            
            if new_text != paragraph.text:
                # Clear existing runs
                for run in paragraph.runs:
                    run.text = ""
                # Add new text to first run
                if paragraph.runs:
                    paragraph.runs[0].text = new_text
                else:
                    paragraph.add_run(new_text)
        
        # Process paragraphs
        for paragraph in doc.paragraphs:
            replace_in_paragraph(paragraph)
        
        # Process tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        replace_in_paragraph(paragraph)
        
        # Save to bytes
        output = io.BytesIO()
        doc.save(output)
        output.seek(0)
        return output
        
    except Exception as e:
        st.error(f"❌ Error filling template: {str(e)}")
        return None

def main():
    st.title("🏠 Universal Insurance Template Auto-Fill")
    st.markdown("Automatically fill insurance templates from photo inspection documents")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.info("💡 **Free to use**: No API key needed for basic models")
        
        api_key = st.text_input("OpenRouter API Key (Optional)", type="password", 
                               help="Get free key at openrouter.ai for better models") or os.getenv("OPENROUTER_API_KEY","")
        
        model = st.selectbox(
            "AI Model",
            [
                "deepseek/deepseek-chat",
                "google/gemini-2.0-flash-exp:free",
                "meta-llama/llama-3.2-3b-instruct:free", 
                "qwen/qwen-2-7b-instruct:free"
            ],
            index=0,
            help="DeepSeek works without API key"
        )
        
        st.markdown("---")
        st.markdown("### 📝 Instructions")
        st.markdown("""
        1. **Upload** valid .docx template
        2. **Upload** photo report PDF(s)  
        3. **Click** process button
        4. **Review** extracted data
        5. **Download** filled template
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Troubleshooting")
        st.markdown("""
        - Ensure DOCX files are valid Word documents
        - Check PDFs contain readable text (not scanned images)
        - For large files, processing may take 1-2 minutes
        """)
    
    # Main interface
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Insurance Template")
        template_file = st.file_uploader(
            "Upload DOCX Template",
            type=['docx'],
            help="Upload a valid Microsoft Word document (.docx) with placeholders like [FIELD_NAME]"
        )
        
        if template_file:
            # Validate file immediately
            template_file.seek(0)
            file_bytes = template_file.read()
            if is_valid_docx(file_bytes):
                st.success("✅ Valid DOCX file detected")
            else:
                st.error("❌ Invalid DOCX file. Please upload a valid Microsoft Word document.")
    
    with col2:
        st.subheader("📑 Photo Reports") 
        pdf_files = st.file_uploader(
            "Upload PDF Reports", 
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more photo inspection report PDFs with readable text"
        )
    
    # Process button
    if st.button("🚀 Process & Fill Template", type="primary", use_container_width=True):
        if not template_file:
            st.error("❌ Please upload a template file")
            return
        
        if not pdf_files:
            st.error("❌ Please upload at least one photo report")
            return
        
        # Validate template file again
        template_file.seek(0)
        if not is_valid_docx(template_file.read()):
            st.error("❌ Invalid template file. Please upload a valid DOCX file.")
            return
        
        # Reset file pointers
        template_file.seek(0)
        for pdf in pdf_files:
            pdf.seek(0)
        
        # Processing pipeline
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Analyze template
            status_text.info("🔍 Step 1/5: Analyzing template structure...")
            template_fields, template_context, template_bytes = extract_template_fields(template_file)
            progress_bar.progress(20)
            
            if not template_fields:
                st.error("""
                ❌ No template fields detected. Possible issues:
                - File is not a valid DOCX
                - Placeholders use different format than [FIELD_NAME]
                - Document is corrupted
                - Try re-saving the template in Microsoft Word
                """)
                return
            
            st.success(f"✅ Found {len(template_fields)} template fields")
            
            with st.expander("📋 View Detected Template Fields"):
                st.json(template_fields)
            
            # Step 2: Extract PDF text
            status_text.info("📄 Step 2/5: Extracting text from photo reports...")
            all_reports_text = ""
            
            for idx, pdf_file in enumerate(pdf_files):
                st.write(f"   Processing: **{pdf_file.name}**")
                text = extract_text_from_pdf(pdf_file)
                if text:
                    all_reports_text += f"\n\n{'='*60}\n"
                    all_reports_text += f"REPORT: {pdf_file.name}\n" 
                    all_reports_text += f"{'='*60}\n\n{text}"
                progress_bar.progress(20 + (30 * (idx + 1) // len(pdf_files)))
            
            if not all_reports_text.strip():
                st.error("❌ No text could be extracted from PDFs. Files may be scanned images.")
                return
            
            st.success(f"✅ Extracted text from {len(pdf_files)} report(s)")
            
            # Step 3: AI Data Extraction  
            status_text.info("🤖 Step 3/5: AI analyzing report content...")
            extracted_data = extract_data_with_llm(
                all_reports_text, 
                template_fields, 
                template_context, 
                api_key, 
                model
            )
            progress_bar.progress(70)
            
            if not extracted_data:
                st.error("❌ AI failed to extract data. Please try again or check API key.")
                return
            
            st.success(f"✅ Successfully extracted data for {len([v for v in extracted_data.values() if v])} fields")
            
            # Display results
            st.subheader("📊 Extracted Information")
            
            df_data = []
            for field, value in extracted_data.items():
                status = "✅" if value else "❌"
                df_data.append({"Field": field, "Value": value, "Status": status})
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Summary
            col1, col2, col3 = st.columns(3)
            filled_count = len([v for v in extracted_data.values() if v])
            
            with col1:
                st.metric("Fields Filled", filled_count)
            with col2:
                st.metric("Fields Empty", len(extracted_data) - filled_count)
            with col3:
                st.metric("Total Fields", len(extracted_data))
            
            # Step 4: Fill template
            status_text.info("✍️ Step 4/5: Filling template with extracted data...")
            filled_doc = fill_template_advanced(template_bytes, extracted_data)
            progress_bar.progress(90)
            
            if not filled_doc:
                st.error("❌ Failed to fill template")
                return
            
            st.success("✅ Template filled successfully!")
            
            # Step 5: Download
            status_text.info("📥 Step 5/5: Preparing download...")
            progress_bar.progress(100)
            
            # Create filename
            template_name = template_file.name.replace('.docx', '')
            insured_name = "Unknown"
            for field in ['XM8_INSURED_NAME', 'INSURED_NAME']:
                if field in extracted_data and extracted_data[field]:
                    insured_name = extracted_data[field]
                    break
            
            filename = f"FILLED_{template_name}_{insured_name.replace(' ', '_')}.docx"
            
            st.download_button(
                label="📥 Download Filled Template",
                data=filled_doc.getvalue(),
                file_name=filename,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )
            
            # Success
            st.balloons()
            st.success("🎉 Processing Complete!")
            st.info("💡 **Next**: Review the downloaded template and make any necessary adjustments.")
            
        except Exception as e:
            st.error(f"❌ Processing error: {str(e)}")
            st.info("🔄 Please try again or check your file formats.")

if __name__ == "__main__":
    main()