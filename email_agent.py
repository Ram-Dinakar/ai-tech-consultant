import json
import os
from datetime import datetime
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from knowledge_base import collection

# Initialize Gemini client
client = genai.Client()

FOLLOWUP_FILE = "followups.json"

# Define structured output format using Pydantic
class EmailAnalysis(BaseModel):
    category: str = Field(description="Category: 'Billing & Refunds', 'Product Support', 'Custom Project Inquiry', or 'Other'")
    summary: str = Field(description="One-sentence summary of the customer's core issue or request")
    draft_reply: str = Field(description="Polite, professional email reply grounded strictly in the provided documentation")
    requires_followup: bool = Field(description="True if a human agent needs to follow up later (e.g., complex refund, custom project, or missing docs)")
    followup_action: str = Field(description="What the human agent needs to do next, or 'None' if no follow-up is needed")

def retrieve_context(query: str) -> str:
    """Fetches top 2 relevant documents from ChromaDB."""
    results = collection.query(query_texts=[query], n_results=2)
    chunks = results["documents"][0]
    if not chunks:
        return "No relevant documentation found."
    return "\n\n---\n\n".join(chunks)

def save_followup(sender: str, subject: str, analysis: EmailAnalysis):
    """Logs emails that need human follow-up into a local JSON tracker."""
    if not analysis.requires_followup:
        return

    records = []
    if os.path.exists(FOLLOWUP_FILE):
        with open(FOLLOWUP_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)

    records.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sender": sender,
        "subject": subject,
        "category": analysis.category,
        "summary": analysis.summary,
        "action_needed": analysis.followup_action,
        "status": "Pending"
    })

    with open(FOLLOWUP_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

def process_incoming_email(sender: str, subject: str, body: str) -> EmailAnalysis:
    """Analyzes an email, searches the knowledge base, drafts a reply, and logs follow-ups."""
    # 1. Search knowledge base using the email subject and body
    context = retrieve_context(f"{subject} {body}")

    # 2. Ask Gemini to classify, draft, and decide on follow-ups using Structured Outputs
    prompt = f"""You are an AI Customer Support & Tech Consultant assistant.
Read the incoming customer email below and use the provided Product Documentation to draft an accurate, helpful reply.

Rules:
- Keep the tone warm, clear, and concise.
- Use ONLY facts from the Product Documentation for policy or feature answers.
- If the customer asks about custom development, enterprise work, or something not in the docs, politely state that a specialist will review it and mark `requires_followup` as True.

Product Documentation:
{context}

Incoming Email:
From: {sender}
Subject: {subject}
Body:
{body}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EmailAnalysis,
            temperature=0.2
        ),
    )

    # Parse JSON into Pydantic model
    result = EmailAnalysis.model_validate_json(response.text)

    # Save follow-up task if needed
    save_followup(sender, subject, result)
    return result

if __name__ == "__main__":
    print("--- Testing Email Automation Module ---")

    # Test 1: Standard Support Question (Should answer from docs, no follow-up needed)
    test_email_1 = {
        "sender": "alex@clientcorp.com",
        "subject": "Question about canceling my plan",
        "body": "Hi team, I signed up 5 days ago and want to know how to cancel my subscription and if I can get my money back. Thanks, Alex"
    }
    res1 = process_incoming_email(**test_email_1)
    print(f"\n[Email 1 Result] Category: {res1.category} | Follow-up: {res1.requires_followup}")
    print(f"Draft Reply:\n{res1.draft_reply}")

    # Test 2: Custom Request (Should flag for follow-up and create followups.json)
    test_email_2 = {
        "sender": "sarah@enterprise.io",
        "subject": "Custom Salesforce integration refund",
        "body": "Hello, we already started custom integration work with your team last week, can we get a refund? Also we want a custom AI dashboard."
    }
    res2 = process_incoming_email(**test_email_2)
    print(f"\n[Email 2 Result] Category: {res2.category} | Follow-up: {res2.requires_followup}")
    print(f"Follow-up Action: {res2.followup_action}")
    print(f"Draft Reply:\n{res2.draft_reply}")