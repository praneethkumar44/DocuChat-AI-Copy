
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import faiss
import numpy as np
import torch


# Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
SIMILARITY_THRESHOLD = 0.25
TOP_K = 3

FALLBACK_RESPONSE = (
    "I couldn't find this information "
    "in the uploaded document."
)


# 1. Extract PDF text with page numbers
def extract_text(pdf_file):

    try:
        reader = PdfReader(pdf_file)

        if reader.is_encrypted:
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        pages = []

        for i, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():
                pages.append({
                    "text": text,
                    "page": i + 1
                })

        if not pages:
            raise ValueError(
                "No readable text found in the PDF."
            )

        return pages

    except Exception as error:
        raise ValueError(
            f"PDF processing failed: {error}"
        ) from error


# 2. Create text chunks with metadata
def create_chunks(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []

    for page in pages:

        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:

            if chunk.strip():

                chunks.append({
                    "text": chunk,
                    "page": page["page"]
                })

    return chunks


# 3. Load embedding model
def load_embedding_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


# 4. Create FAISS vector index
def create_index(chunks, model):

    if not chunks:
        raise ValueError("No chunks available.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# 5. Retrieve relevant document chunks
def search_documents(
    question,
    chunks,
    index,
    model,
    k=TOP_K,
    threshold=SIMILARITY_THRESHOLD
):

    if not question or not question.strip():
        return []

    if index.ntotal == 0 or k <= 0:
        return []

    query = model.encode(
        [question],
        normalize_embeddings=True
    )

    query = np.array(
        query,
        dtype="float32"
    )

    scores, indices = index.search(
        query,
        min(k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if 0 <= idx < len(chunks) and score >= threshold:

            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return results


# 6. Load FLAN-T5 language model
def load_llm():

    model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    llm = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    llm.eval()

    return tokenizer, llm


# 7. Generate AI answer
def generate_answer(question, results, tokenizer, llm):

    if not results:
        return FALLBACK_RESPONSE

    context = "\n".join(
        result["text"] for result in results
    )

    prompt = f"""
    Answer the question using only the given context.
    Do not invent information.
    If the answer is missing, say I don't know.

    Question: {question}

    Context: {context}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    if not answer:
        return FALLBACK_RESPONSE

    if answer.lower().rstrip(".!") in [
        "i don't know",
        "i do not know",
        "unknown",
        "not available"
    ]:
        return FALLBACK_RESPONSE

    return answer
