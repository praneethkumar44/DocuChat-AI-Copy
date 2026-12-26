# 🤖 DocuChat AI

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG).

DocuChat AI allows users to upload PDF documents, ask natural language questions, and receive AI-generated answers with retrieved source references.

## Features

- PDF uploading and text extraction
- Semantic document search
- AI-generated answers
- Page-level source references
- Similarity scores
- Configurable retrieval parameters
- Chat history management
- Response time monitoring
- PDF validation and error handling
- RAG evaluation pipeline

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web interface |
| PyPDF | PDF processing |
| LangChain Text Splitters | Document chunking |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| FLAN-T5 | Answer generation |
| PyTorch | Model inference |

## Architecture

PDF Upload → Text Extraction → Chunking → Embeddings → FAISS Index

User Question → Query Embedding → Semantic Retrieval → FLAN-T5 → Generated Answer

## Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Usage

1. Upload a text-based PDF document.
2. Enter a question about the document.
3. View the AI-generated answer.
4. Expand the retrieved sources to verify the information.
5. Adjust retrieval settings if necessary.

## Evaluation

Run the evaluation script:

```bash
python evaluate.py
```

Evaluation metrics include:

- Answer accuracy
- Page-level Hit@3
- Rejection accuracy
- Average response latency

## Project Structure

```text
DocuChat-AI/
├── app.py
├── rag.py
├── evaluate.py
├── requirements.txt
├── sample_employee_handbook.pdf
├── .gitignore
└── README.md
```

## Limitations

- Scanned PDFs require OCR, which is not currently supported.
- Generated answers may contain inaccuracies.
- Follow-up questions are processed independently.
- Retrieval settings require further evaluation.

## Future Improvements

- Multiple document support
- OCR integration
- Hybrid search
- Advanced language models
- Conversational retrieval
- Cloud deployment