# AI Engineer - Assignment

## Setup

1. Create & activate a virtual environment (recommended)
   python -m venv venv
   source venv/bin/activate # linux/mac
   venv\Scripts\activate # windows

2. Install dependencies:
   pip install -r requirements.txt

## Task 1 (alignment)

- Put RGB (\_Z.JPG) and Thermal (\_T.JPG) pairs in `task_1_input/`
- Run:
  python task_1_code.py
- Outputs: `task_1_output/` (XXXX_AT.JPG and overlay images)

## Task 2 (change detection)

- Put before (X.jpg) and after (X~2.jpg) images in `task_2_input/`
- Run:
  python task_2_code.py
- Outputs: `task_2_output/` (annotated X~3.jpg and masks)

## Task 3 (Streamlit + LLM)

- Export an OPENROUTER API key to env var:
  export OPENROUTER_API_KEY="your_api_key" # linux/mac
  set OPENROUTER_API_KEY="your_api_key" # windows

- Or paste API key in the app when prompted.
- Run the app:
  streamlit run task_3_code.py
- Upload template .docx and photo report PDFs and click Generate.
- Download filled docx or find it in `task_3_output/`

## Notes & Tips

- Tweak thresholds in Task 2 (THRESH, MIN_AREA) to match scene lighting / object size.
- If Task 1 alignment fails for some pairs, inspect saved overlay images to decide if manual tuning (increase ORB features, change RANSAC params) helps.
- For Task 3, test with simple templates and known text first. Improve LLM prompt or LLM model if mapping quality is poor.
