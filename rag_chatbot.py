# rag_chatbot.py
# from langchain.schema import Document
# rag_chatbot.py
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.llms import LlamaCpp
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from docling.parse import Parser


import os
import glob

from utils.intent_classifier import classify_intent
from utils.rag_pipeline import rag_search
from utils.db_query import generate_sql, run_sql


MODEL_PATH = "models/phi3.gguf"
DB_DIR = "vectordb"
DATA_DIR = "data"

def load_llm():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return LlamaCpp(
        model_path=MODEL_PATH,
        n_ctx=4096,
        n_threads=6,
        temperature=0.2,
        verbose=False
    )

# def load_documents():
#     docs = []
#     for file in glob.glob(f"{DATA_DIR}/*"):
#         parsed = read_document(file)
#         docs.append(Document(page_content=str(parsed), metadata={"source": file}))
#     return docs

def load_documents():
    docs = []
    parser = Parser()

    # Ensure data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    for file_path in glob.glob(f"{DATA_DIR}/*"):
        # Skip directories
        if os.path.isdir(file_path):
            continue
        try:
            parsed = parser.parse(file_path)
            text = parsed.text()  # get plain text
            if text.strip():  # Only add non-empty documents
                docs.append(Document(page_content=text, metadata={"source": file_path}))
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    return splitter.split_documents(docs)

def init_vectordb():
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Ensure DB directory exists
    os.makedirs(DB_DIR, exist_ok=True)
    
    # Check if vector DB already exists by checking if directory has files
    if not os.listdir(DB_DIR):
        docs = load_documents()
        if not docs:
            print("Warning: No documents found to load.")
            # Create empty vector DB
            vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embedder)
        else:
            chunks = split_docs(docs)
            vectordb = Chroma.from_documents(chunks, embedder, persist_directory=DB_DIR)
        print("Vector DB created.")
    else:
        vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embedder)
        print("Vector DB loaded.")

    return vectordb

def chatbot():
    try:
        llm = load_llm()
        vectordb = init_vectordb()

        print("Chatbot is ready! (Type 'quit' to exit)\n")

        while True:
            query = input("You: ")

            if query.lower() in ["quit", "exit"]:
                break

            if not query.strip():
                continue

            try:
                intent = classify_intent(llm, query)

                if intent == "document_question":
                    context, score = rag_search(vectordb, query)

                    if context is None:
                        print("AI: Answer not found in documents.\n")
                    else:
                        response = llm(f"Using this context:\n{context}\n\nAnswer the question: {query}")
                        print("AI:", response, "\n")

                elif intent == "database_question":
                    sql = generate_sql(llm, query)
                    if sql is None:
                        print("AI: Failed to generate SQL.\n")
                    else:
                        data = run_sql(sql)
                        print("AI:", data, "\n")

                else:
                    response = llm(query)
                    print("AI:", response, "\n")
            except Exception as e:
                print(f"AI: Error processing your query: {str(e)}\n")
    except Exception as e:
        print(f"Error initializing chatbot: {str(e)}")
        print("Please check your model path and dependencies.")


if __name__ == "__main__":
    chatbot()
