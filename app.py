
import streamlit as st
import hashlib
import time

from rag import (
    extract_text,
    create_chunks,
    load_embedding_model,
    create_index,
    search_documents,
    load_llm,
    generate_answer,
    SIMILARITY_THRESHOLD,
    TOP_K
)


# 1. Page configuration
st.set_page_config(
    page_title="DocuChat AI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 DocuChat AI")
st.subheader("AI Document Chatbot using RAG")

st.caption(
    "Upload a PDF, ask questions and explore document sources."
)


# 2. Load and cache AI models
@st.cache_resource
def get_models():

    model = load_embedding_model()
    tokenizer, llm = load_llm()

    return model, tokenizer, llm


# 3. Display source information
def display_sources(sources):

    if sources:

        with st.expander("View retrieved sources"):

            for source in sources:

                st.markdown(
                    f"**Page {source['page']}**"
                )

                st.caption(
                    f"Similarity score: {source['score']:.2f}"
                )

                st.write(source["text"])

                st.divider()


# 4. Sidebar settings
st.sidebar.title("DocuChat AI")

st.sidebar.header("Retrieval Settings")

threshold = st.sidebar.slider(
    "Similarity threshold",
    min_value=0.0,
    max_value=1.0,
    value=SIMILARITY_THRESHOLD,
    step=0.05
)

top_k = st.sidebar.slider(
    "Number of retrieved chunks",
    min_value=1,
    max_value=5,
    value=TOP_K
)

st.sidebar.divider()

st.sidebar.header("Technology Stack")

st.sidebar.markdown("""
- Python
- Streamlit
- LangChain
- Sentence Transformers
- FAISS
- FLAN-T5
""")


# 5. Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    # Load models with error handling
    try:

        with st.spinner("Loading AI models..."):

            model, tokenizer, llm = get_models()

    except Exception as error:

        st.error(f"Model loading failed: {error}")
        st.stop()


    # Identify uploaded document
    file_id = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()


    # 6. Process new documents
    if st.session_state.get("file_id") != file_id:

        try:

            with st.spinner("Processing document..."):

                pages = extract_text(uploaded_file)

                chunks = create_chunks(pages)

                index = create_index(chunks, model)

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.messages = []
                st.session_state.file_id = file_id
                st.session_state.page_count = len(pages)

        except Exception as error:

            st.error(f"Document processing failed: {error}")
            st.stop()


    chunks = st.session_state.chunks
    index = st.session_state.index

    st.success("Document processed successfully!")


    # 7. Document statistics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Readable Pages",
        st.session_state.page_count
    )

    col2.metric(
        "Text Chunks",
        len(chunks)
    )

    col3.metric(
        "Vector Dimensions",
        index.d
    )


    # 8. Clear chat history
    if st.sidebar.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()


    # 9. Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if "response_time" in message:

                st.caption(
                    f"Response time: "
                    f"{message['response_time']:.2f} seconds"
                )

            if "sources" in message:

                display_sources(message["sources"])


    # 10. Accept user question
    question = st.chat_input(
        "Ask a question about your document"
    )


    if question and question.strip():

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.write(question)


        # 11. Generate AI response
        with st.chat_message("assistant"):

            try:

                start_time = time.perf_counter()

                with st.spinner("Generating answer..."):

                    results = search_documents(
                        question,
                        chunks,
                        index,
                        model,
                        k=top_k,
                        threshold=threshold
                    )

                    answer = generate_answer(
                        question,
                        results,
                        tokenizer,
                        llm
                    )

                response_time = (
                    time.perf_counter() - start_time
                )

                st.write(answer)

                st.caption(
                    f"Response time: "
                    f"{response_time:.2f} seconds"
                )

                display_sources(results)


                # Save answer and sources
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results,
                    "response_time": response_time
                })

            except Exception as error:

                st.error(
                    f"Answer generation failed: {error}"
                )


else:

    # Clear previous document state
    for key in [
        "file_id", "chunks", "index",
        "messages", "page_count"
    ]:
        st.session_state.pop(key, None)

    st.info("Please upload a PDF document to get started.")
