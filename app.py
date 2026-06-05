import gradio as gr

from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

# -------------------------
# Load LLM
# -------------------------

model_name = "google/flan-t5-large"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# -------------------------
# Embeddings
# -------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

retriever = None


def generate_answer(prompt):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=150
    )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


def process_pdfs(files):

    global retriever

    all_docs = []

    for file in files:

        loader = PyPDFLoader(file.name)

        docs = loader.load()

        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(all_docs)

    vector_store = QdrantVectorStore.from_documents(
        chunks,
        embedding_model,
        location=":memory:",
        collection_name="pdf_collection"
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k":5}
    )

    return f"Processed {len(files)} PDF(s)"


def chat(message, history):

    global retriever

    if retriever is None:
        return "Please upload PDFs first."

    docs_found = retriever.invoke(message)

    context = "\n".join(
        [doc.page_content for doc in docs_found]
    )

    prompt = f"""
Context:
{context}

Question:
{message}

Answer:
"""

    answer = generate_answer(prompt)

    source = docs_found[0].page_content[:300]

    return f"""
Answer:
{answer}

----------------------

Source:
{source}
"""


with gr.Blocks() as demo:

    gr.Markdown("# PDF RAG Chatbot")

    pdf_files = gr.File(
        file_count="multiple",
        file_types=[".pdf"]
    )

    upload_btn = gr.Button("Process PDFs")

    status = gr.Textbox(label="Status")

    gr.ChatInterface(fn=chat)

    upload_btn.click(
        process_pdfs,
        inputs=pdf_files,
        outputs=status
    )

demo.launch()