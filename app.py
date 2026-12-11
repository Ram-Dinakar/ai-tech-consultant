import os
import json
import streamlit as st
from knowledge_base import ingest_documents, ask_knowledge_base
from email_agent import process_incoming_email, FOLLOWUP_FILE
from proposal_agent import generate_proposal_from_notes 
from knowledge_base import collection
if collection.count() == 0:
    ingest_documents("./docs")

st.set_page_config(page_title="AI Tech Consultant", page_icon="🤖", layout="wide")

st.title("🤖 AI Tech Consultant Dashboard")
st.markdown("Automate product Q&A, customer email drafting, and meeting-to-proposal scoping.")

# Sidebar: Knowledge Base Ingestion & File Uploader
with st.sidebar:
    st.header("📚 Knowledge Base Manager")
    st.write("Upload `.txt` help articles or `.png`/`.jpg` product screenshots to update the AI.")

    uploaded_files = st.file_uploader(
        "Add Help Docs or Screenshots",
        type=["txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if uploaded_files:
        os.makedirs("./docs", exist_ok=True)
        for file in uploaded_files:
            file_path = os.path.join("./docs", file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to ./docs!")

    if st.button("🔄 Re-Index Knowledge Base", use_container_width=True):
        with st.spinner("Processing text and analyzing screenshots with Gemini Vision..."):
            ingest_documents("./docs")
        st.success("Knowledge Base updated!")

# Main Interface Tabs
tab1, tab2, tab3 = st.tabs([
    "1️⃣ Product Q&A (RAG)",
    "2️⃣ Email Triage & Drafts",
    "3️⃣ Meeting-to-Proposal"
])

# --- TAB 1: Product Knowledge Retrieval ---
with tab1:
    st.subheader("Ask Product & Policy Questions")
    user_q = st.text_input(
        "Enter a customer question:",
        placeholder="e.g., How many days do I have to ask for a refund?"
    )
    if st.button("Get Answer", key="btn_qa"):
        if user_q.strip():
            with st.spinner("Searching documentation..."):
                answer = ask_knowledge_base(user_q)
            st.markdown("### Answer")
            st.info(answer)
        else:
            st.warning("Please enter a question first.")

# --- TAB 2: Automated Email Responses ---
with tab2:
    st.subheader("Process Incoming Customer Email")
    col1, col2 = st.columns([1, 1])

    with col1:
        sender = st.text_input("Sender Email", value="alex@clientcorp.com")
        subject = st.text_input("Email Subject", value="How do I cancel my subscription?")
        body = st.text_area(
            "Email Body",
            height=150,
            value="Hi team, I signed up 5 days ago and want to know how to cancel and get a refund."
        )
        process_btn = st.button("Analyze & Draft Reply", key="btn_email")

    with col2:
        if process_btn:
            with st.spinner("Triaging email and drafting response..."):
                analysis = process_incoming_email(sender, subject, body)
            st.markdown(f"**Category:** `{analysis.category}`")
            st.markdown(f"**Summary:** {analysis.summary}")

            if analysis.requires_followup:
                st.error(f"⚠️ **Follow-Up Required:** {analysis.followup_action}")
            else:
                st.success("✅ **No Human Follow-Up Needed**")

            st.markdown("### Drafted Reply")
            st.text_area("Copy-ready email:", value=analysis.draft_reply, height=180)

    # Display Logged Follow-Ups
    st.divider()
    st.subheader("📋 Pending Human Follow-Ups (`followups.json`)")
    if os.path.exists(FOLLOWUP_FILE):
        with open(FOLLOWUP_FILE, "r", encoding="utf-8") as f:
            followups = json.load(f)
        if followups:
            st.dataframe(followups, use_container_width=True)
        else:
            st.write("No pending follow-ups.")
    else:
        st.write("No follow-ups logged yet.")

# --- TAB 3: Meeting-to-Proposal Conversion ---
with tab3:
    st.subheader("Convert Meeting Notes into a Scope of Work")
    default_notes = (
        "Call with Acme Logistics:\n"
        "- Want to onboard 200 users next month.\n"
        "- Asked if the dashboard can display custom shipping metrics.\n"
        "- Need a custom Salesforce integration for automated billing.\n"
        "- Asked if custom integrations are refundable if they change their mind."
    )
    meeting_notes = st.text_area("Paste raw meeting notes or transcript:", value=default_notes, height=160)

    if st.button("Generate Proposal & Estimates", key="btn_proposal"):
        if meeting_notes.strip():
            with st.spinner("Analyzing requirements against product capabilities..."):
                proposal = generate_proposal_from_notes(meeting_notes)

            st.success(f"**{proposal.project_title}** | Estimated Timeline: **{proposal.total_estimated_timeline}**")

            st.markdown("### ❓ Clarifying Questions for the Client")
            for q in proposal.clarifying_questions:
                st.markdown(f"- {q}")

            st.markdown("### 📊 Feature Fit & Effort Breakdown")
            st.table([item.model_dump() for item in proposal.scope_breakdown])

            st.markdown("### 📄 Client-Ready Proposal (Markdown)")
            st.markdown(proposal.formal_proposal_markdown)
            st.download_button(
                label="⬇️ Download Proposal (.md)",
                data=proposal.formal_proposal_markdown,
                file_name="client_proposal.md",
                mime="text/markdown"
            )
        else:
            st.warning("Please paste some meeting notes first.")