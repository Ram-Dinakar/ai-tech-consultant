from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from knowledge_base import collection

# Initialize Gemini client
client = genai.Client()

# Structured schema for the Meeting-to-Proposal pipeline
class FeatureEstimate(BaseModel):
    feature_name: str = Field(description="Name of the requested feature or requirement")
    status: str = Field(description="'Supported Out-of-the-Box' or 'Custom Development Needed'")
    effort_size: str = Field(description="'None (Built-in)', 'Small (1-3 days)', 'Medium (1-2 weeks)', or 'Large (3-4+ weeks)'")
    notes: str = Field(description="Technical reasoning based on existing product docs")

class ProjectProposal(BaseModel):
    project_title: str = Field(description="Professional title for the client proposal")
    executive_summary: str = Field(description="Clear summary of the client's goals and proposed solution")
    clarifying_questions: list[str] = Field(description="3 to 5 specific questions to ask the client to resolve vague requirements")
    scope_breakdown: list[FeatureEstimate] = Field(description="Itemized list of requirements, product fit, and effort estimates")
    total_estimated_timeline: str = Field(description="Overall estimated delivery timeline (e.g., '2 to 3 weeks')")
    formal_proposal_markdown: str = Field(description="Complete, client-ready Scope of Work & Proposal formatted in clean Markdown")

def check_product_capabilities(notes: str) -> str:
    """Queries ChromaDB to see what features or policies already exist."""
    results = collection.query(query_texts=[notes], n_results=3)
    chunks = results["documents"][0]
    if not chunks:
        return "No existing product documentation found."
    return "\n\n---\n\n".join(chunks)

def generate_proposal_from_notes(meeting_notes: str) -> ProjectProposal:
    """Converts raw meeting notes into clarifying questions, estimates, and a formal proposal."""
    existing_docs = check_product_capabilities(meeting_notes)

    prompt = f"""You are a Senior AI Solutions Architect & Tech Consultant.
Analyze the raw client meeting notes below and compare them against our Existing Product Documentation.

Your tasks:
1. Translate vague client requests into concrete technical requirements.
2. Check our Existing Product Documentation to see what is already supported out-of-the-box versus what requires custom development.
3. List 3-5 sharp clarifying questions for any ambiguous parts of the meeting notes.
4. Estimate engineering effort realistically for each item.
5. Write a polished, client-ready Scope of Work (SOW) and Proposal in Markdown.

Existing Product Documentation:
{existing_docs}

Raw Client Meeting Notes:
{meeting_notes}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ProjectProposal,
            temperature=0.3
        ),
    )

    return ProjectProposal.model_validate_json(response.text)

if __name__ == "__main__":
    print("--- Testing Meeting-to-Proposal Module ---")

    sample_notes = """
    Call with Acme Logistics (Jan 15):
    - They want to onboard 200 team members next month.
    - Ask: "Can we make the dashboard show custom shipping metrics automatically?"
    - They also mentioned needing a custom Salesforce sync so billing updates automatically.
    - Worried about risk: asked if they can get a refund if the custom integration doesn't work out.
    - Need a rough timeline and proposal by Friday.
    """

    proposal = generate_proposal_from_notes(sample_notes)

    print(f"\nProject Title: {proposal.project_title}")
    print(f"Estimated Timeline: {proposal.total_estimated_timeline}")

    print("\nClarifying Questions for Client:")
    for i, q in enumerate(proposal.clarifying_questions, 1):
        print(f"  {i}. {q}")

    print("\nScope & Effort Breakdown:")
    for item in proposal.scope_breakdown:
        print(f"  - {item.feature_name} [{item.status}] -> Effort: {item.effort_size}")

    # Save the formal proposal to a Markdown file so you can inspect it
    with open("sample_proposal.md", "w", encoding="utf-8") as f:
        f.write(proposal.formal_proposal_markdown)
    print("\nSaved full client proposal to 'sample_proposal.md'!")