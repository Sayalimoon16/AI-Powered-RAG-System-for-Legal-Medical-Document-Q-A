
import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

from src.prompt_templates import LEGAL_PROMPT, MEDICAL_PROMPT


# -----------------------
# Load Environment
# -----------------------
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found in environment or Streamlit Secrets."
    )


# -----------------------
# Groq Client
# -----------------------
client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-20b"


# -----------------------
# Build Context
# -----------------------
def build_context(chunks):

    context = []

    for c in chunks:

        if not isinstance(c, dict):
            continue

        text = c.get("text") or ""
        source = c.get("source") or "Unknown Document"

        page = c.get("page")
        if page is None:
            page = "Unknown Page"

        if not text.strip():
            continue

        context.append(
            f"{text}\n(Source: {source}, Page {page})"
        )

    return "\n\n".join(context)


# -----------------------
# Generate Answer
# -----------------------
def generate_answer(question, retrieved_chunks, domain_mode):

    # No results guard
    if not retrieved_chunks:
        return "The document does not contain information about this."

    # Handle invalid retrieval results
    if isinstance(retrieved_chunks, str):
        return "The document does not contain information about this."

    valid_chunks = [
        chunk for chunk in retrieved_chunks
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    if not valid_chunks:
        return "No relevant information found in the document."

    # Build document context
    context = build_context(valid_chunks)

    if not context.strip():
        return "No relevant document context is available."


    # -----------------------
    # Select Domain Prompt
    # -----------------------
    if domain_mode == "Legal":

        prompt_template = LEGAL_PROMPT

    elif domain_mode == "Medical":

        prompt_template = MEDICAL_PROMPT

    else:

        doc_type = str(
            valid_chunks[0].get("doc_type", "legal")
        ).lower()

        if doc_type == "medical":
            prompt_template = MEDICAL_PROMPT
        else:
            prompt_template = LEGAL_PROMPT


    # -----------------------
    # Format Prompt
    # -----------------------
    prompt = prompt_template.format(
        context=context,
        question=question
    )


    # -----------------------
    # Call Groq LLM
    # -----------------------
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the given document context. "
                    "Do not invent information or source citations."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    return answer or "Unable to generate an answer."
