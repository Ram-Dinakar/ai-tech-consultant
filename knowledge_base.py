import os
import glob
from PIL import Image
import chromadb
from google import genai

# Initialize Gemini client (automatically reads GEMINI_API_KEY from environment)
client = genai.Client()

# Initialize local persistent ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="product_docs")

def describe_image(image_path: str) -> str:
    """Uses Gemini Vision to extract searchable text and UI steps from screenshots."""
    img = Image.open(image_path)
    prompt = (
        "Analyze this product screenshot. Describe all visible UI elements, "
        "menu options, settings, and step-by-step instructions a user would follow here."
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[img, prompt]
    )
    return response.text

def ingest_documents(docs_folder: str = "./docs"):
    """Reads .txt files and .png/.jpg images, then stores them in ChromaDB."""
    documents = []
    metadatas = []
    ids = []

    # 1. Process Text Files
    for filepath in glob.glob(os.path.join(docs_folder, "*.txt")):
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            documents.append(content)
            metadatas.append({"source": filename, "type": "text"})
            ids.append(filename)
            print(f"Loaded text file: {filename}")

    # 2. Process Screenshot Images
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for filepath in glob.glob(os.path.join(docs_folder, ext)):
            filename = os.path.basename(filepath)
            print(f"Analyzing screenshot with Vision AI: {filename}...")
            description = describe_image(filepath)
            documents.append(f"Screenshot ({filename}) details:\n{description}")
            metadatas.append({"source": filename, "type": "image"})
            ids.append(filename)

    # Save to Vector Database
    if documents:
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        print(f"Successfully indexed {len(documents)} documents into ChromaDB!")
    else:
        print("No documents found in ./docs folder.")

def ask_knowledge_base(question: str) -> str:
    """Retrieves relevant docs and generates an accurate answer."""
    results = collection.query(query_texts=[question], n_results=2)
    retrieved_chunks = results["documents"][0]

    if not retrieved_chunks:
        return "I could not find any relevant information in the product documentation."

    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""You are a helpful SaaS Product Support AI. Answer the customer's question strictly using the provided documentation context below. If the answer is not in the context, say you do not have that information.

Documentation Context:
{context}

Customer Question: {question}
Answer:"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

if __name__ == "__main__":
    # Step 1: Index the files in ./docs
    ingest_documents()

    # Step 2: Test asking a question
    print("\n--- Testing Knowledge Base ---")
    sample_q = "How many days do I have to ask for a refund, and where do I cancel?"
    print(f"Q: {sample_q}")
    print(f"A: {ask_knowledge_base(sample_q)}")