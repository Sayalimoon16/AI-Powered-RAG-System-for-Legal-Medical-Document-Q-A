import sys
import os
import hashlib
import logging
import tempfile
from threading import Lock
from io import BytesIO
from pathlib import Path

# ------------------------
# PROJECT ROOT
# ------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import streamlit as st

from src.ingestion import extract_pdf_text
from src.chunker_data import chunk_documents
from src.embedder import build_domain_indexes
from src.retriever import retrieve, load_model, load_index
from src.LLM_chain import generate_answer, MODEL
from src.utils import check_empty_pdf, setup_logger, validate_env


# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide"
)


# ------------------------
# INITIAL SETUP
# ------------------------
setup_logger()
validate_env()

FAISS_PATH = BASE_DIR / "output" / "faiss_indexes"
FAISS_PATH.mkdir(parents=True, exist_ok=True)

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_CHUNKS = 1000
MAX_HISTORY_MESSAGES = 20


# ------------------------
# CACHE AI MODELS
# ------------------------
@st.cache_resource
def get_embedding_model():
    return load_model()


@st.cache_resource
def get_speech_model():
    import whisper
    return whisper.load_model("tiny", device="cpu")


@st.cache_resource
def get_index_build_lock():
    # The existing index writer uses a shared output directory.
    return Lock()


# ------------------------
# PAGE TITLE
# ------------------------
st.title("🤖 AI RAG Document Assistant")


# ------------------------
# SESSION STATE
# ------------------------
default_state = {
    "messages": [],
    "index": None,
    "metadata": None,
    "chunk_ids": None,
    "score": None,
    "filename": None,
    "file_hash": None,
    "doc_loaded": False,
    "last_audio_hash": None
}

for key, value in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ------------------------
# RESET DOCUMENT
# ------------------------
def reset_document():

    st.session_state.messages = []
    st.session_state.index = None
    st.session_state.metadata = None
    st.session_state.chunk_ids = None
    st.session_state.score = None
    st.session_state.filename = None
    st.session_state.file_hash = None
    st.session_state.doc_loaded = False
    st.session_state.last_audio_hash = None


# ------------------------
# SIDEBAR
# ------------------------
with st.sidebar:

    st.header("⚙️ System")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    st.caption("Demo only: use sample PDFs, not confidential documents. Max 10 MB.")

    domain_mode = st.selectbox(
        "Select Domain",
        ["Auto-Detect", "Legal", "Medical"]
    )

    enable_voice = st.checkbox(
        "Enable Voice Input",
        value=False
    )

    enable_audio_output = st.checkbox(
        "Enable Audio Response",
        value=False
    )

    st.divider()

    st.write("Embedding Model")
    st.success("MiniLM-L6-v2")

    st.write("Vector DB")
    st.success("FAISS")

    st.write("LLM")
    st.success(MODEL)

    if st.session_state.score is not None:
        st.metric(
            "Retrieval Score",
            f"{st.session_state.score:.2f}"
        )

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.score = None
        st.rerun()


# ------------------------
# PROCESS PDF
# ------------------------
if uploaded_file is not None:

    if uploaded_file.size > MAX_PDF_BYTES:
        reset_document()
        st.error("Please upload a PDF of 10 MB or less.")
        st.stop()

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if file_hash != st.session_state.file_hash:

        reset_document()

        st.session_state.filename = uploaded_file.name
        st.session_state.file_hash = file_hash

    if not st.session_state.doc_loaded:

        pdf_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp:

                tmp.write(file_bytes)
                pdf_path = tmp.name

            with st.spinner("Processing document..."):

                pages = extract_pdf_text(
                    pdf_path,
                    uploaded_file.name
                )

                check_empty_pdf(pages)

                if not pages:
                    raise ValueError("No readable pages found.")

                chunks = chunk_documents(pages)

                if not chunks:
                    raise ValueError("No document chunks found.")

                if len(chunks) > MAX_CHUNKS:
                    st.warning("This document is too large for the demo. Please upload a shorter PDF.")
                    st.stop()

                # Serialize build + load within this process to reduce
                # concurrent writes to the existing shared FAISS path.
                with get_index_build_lock():
                    build_domain_indexes(chunks)
                    index, metadata, chunk_ids = load_index(
                        str(FAISS_PATH),
                        "combined_index"
                    )

                if index is None:
                    raise ValueError("FAISS index could not be loaded.")

                st.session_state.index = index
                st.session_state.metadata = metadata
                st.session_state.chunk_ids = chunk_ids
                st.session_state.doc_loaded = True

            st.success("✅ Document Ready")

        except Exception:

            logging.exception("PDF processing failed")

            st.session_state.doc_loaded = False
            st.session_state.index = None
            st.session_state.metadata = None
            st.session_state.chunk_ids = None

            st.error(
                "Unable to process this PDF. "
                "Please upload a readable document and try again."
            )

        finally:

            if pdf_path and os.path.exists(pdf_path):
                os.remove(pdf_path)

    else:
        st.success(
            f"✅ Document Ready: {st.session_state.filename}"
        )

else:

    if st.session_state.file_hash is not None:
        reset_document()

    st.info("📄 Please upload a PDF from the sidebar.")


# ------------------------
# DISPLAY CHAT HISTORY
# ------------------------
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.write(msg["content"])

        sources = msg.get("sources", [])

        if sources:

            st.markdown("**📚 Sources**")

            for r in sources:

                source = r.get("source") or "Unknown Document"

                page = r.get("page")

                if page is None:
                    page = "Unknown Page"

                with st.expander(
                    f"{source} — Page {page}"
                ):
                    st.write(r.get("text", ""))


# ------------------------
# VOICE INPUT
# ------------------------
voice_question = None

if enable_voice and st.session_state.doc_loaded:

    from streamlit_mic_recorder import mic_recorder

    st.subheader("🎤 Voice Question")

    audio = mic_recorder(
        start_prompt="Start Recording",
        stop_prompt="Stop Recording",
        key="voice_recorder"
    )

    if audio and audio.get("bytes"):

        audio_bytes = audio["bytes"]

        audio_hash = hashlib.sha256(
            audio_bytes
        ).hexdigest()

        if audio_hash != st.session_state.last_audio_hash:

            st.session_state.last_audio_hash = audio_hash

            audio_path = None

            try:

                audio_format = audio.get("format", "webm")

                suffix = (
                    ".wav" if audio_format == "wav"
                    else ".webm"
                )

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_audio:

                    temp_audio.write(audio_bytes)
                    audio_path = temp_audio.name

                with st.spinner("Transcribing audio..."):

                    speech_model = get_speech_model()

                    result = speech_model.transcribe(
                        audio_path,
                        fp16=False
                    )

                    voice_question = result.get(
                        "text", ""
                    ).strip()

                if voice_question:
                    st.success(
                        f"You said: {voice_question}"
                    )

            except Exception:

                logging.exception("Voice transcription failed")

                st.warning(
                    "Voice recording could not be processed. "
                    "Please use text input instead."
                )

            finally:

                if audio_path and os.path.exists(audio_path):
                    os.remove(audio_path)


# ------------------------
# TEXT INPUT
# ------------------------
text_question = st.chat_input(
    "Ask something about your document...",
    disabled=not st.session_state.doc_loaded
)

question = voice_question or text_question


# ------------------------
# QUESTION PROCESS
# ------------------------
if question and question.strip():

    if (
        not st.session_state.doc_loaded
        or st.session_state.index is None
    ):

        st.warning("Please upload a PDF first.")
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching document..."):

                results = retrieve(
                    question,
                    st.session_state.index,
                    st.session_state.metadata,
                    st.session_state.chunk_ids,
                    get_embedding_model(),
                    k=5,
                    doc_type=(
                        domain_mode.lower()
                        if domain_mode != "Auto-Detect"
                        else None
                    )
                )

            # Validate retrieval results
            if not isinstance(results, (list, tuple)):
                results = []

            valid_results = [
                r for r in results
                if isinstance(r, dict)
                and isinstance(r.get("text"), str)
                and r["text"].strip()
            ]

            # Generate Answer
            if valid_results:

                with st.spinner("Generating answer..."):

                    answer = generate_answer(
                        question,
                        valid_results,
                        domain_mode
                    )

            else:

                answer = (
                    "The document does not contain "
                    "relevant information about this question."
                )

            st.write(answer)

            # Save response and sources
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": valid_results[:3]
            })

            st.session_state.messages = st.session_state.messages[-MAX_HISTORY_MESSAGES:]


            # ------------------------
            # RETRIEVAL SCORE
            # ------------------------
            st.session_state.score = None

            if valid_results:

                score = valid_results[0].get("score")

                try:

                    if score is not None:
                        st.session_state.score = float(score)

                except (ValueError, TypeError):

                    st.session_state.score = None


            # ------------------------
            # DISPLAY SOURCES
            # ------------------------
            if valid_results:

                st.subheader("📚 Sources")

                for r in valid_results[:3]:

                    source = (
                        r.get("source")
                        or "Unknown Document"
                    )

                    page = r.get("page")

                    if page is None:
                        page = "Unknown Page"

                    text = r.get("text", "")

                    with st.expander(
                        f"{source} — Page {page}"
                    ):

                        st.write(text)


            # ------------------------
            # VOICE OUTPUT
            # ------------------------
            if enable_audio_output and answer:

                try:

                    from gtts import gTTS

                    tts = gTTS(text=answer, lang="en")

                    audio_buffer = BytesIO()

                    tts.write_to_fp(audio_buffer)

                    audio_buffer.seek(0)

                    st.audio(
                        audio_buffer.getvalue(),
                        format="audio/mp3"
                    )

                except Exception:

                    logging.exception("Audio generation failed")

                    st.warning(
                        "Audio response is currently unavailable. "
                        "You can still read the text answer."
                    )

        except Exception:

            logging.exception("Question processing failed")

            st.error(
                "Unable to generate an answer right now. "
                "Please try again."
            )
