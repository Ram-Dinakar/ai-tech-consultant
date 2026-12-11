# AI Tech Consultant Capstone

An AI-powered assistant that automates product support, customer email triage, and project scoping for a SaaS business.

## Features
1. **Multimodal Knowledge Base (`knowledge_base.py`):** Indexes `.txt` help articles and `.png`/`.jpg` product screenshots using Gemini Vision and ChromaDB.
2. **Automated Email Triage (`email_agent.py`):** Categorizes incoming emails, drafts policy-grounded replies, and logs follow-up tasks to `followups.json`.
3. **Meeting-to-Proposal Generator (`proposal_agent.py`):** Converts raw meeting notes into clarifying questions, engineering effort estimates, and a downloadable Markdown Scope of Work.
4. **Web Dashboard (`app.py`):** Interactive Streamlit interface connecting all three modules.

## How to Run
1. Install dependencies:
   `pip install -r requirements.txt`
2. Set your Gemini API key in PowerShell:
   `$env:GEMINI_API_KEY="your_api_key_here"`
3. Launch the web app:
   `py -m streamlit run app.py`