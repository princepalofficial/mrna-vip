import time
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PERSIST_DIR = 'outputs/chroma_store'

def build_index(doc_path: str):
    with open(doc_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", ""],
    )
    chunks = splitter.split_text(raw_text)
    print(f"Split guideline document into {len(chunks)} chunks")

    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(texts=chunks,
                                    embedding=embeddings_model,
                                    persist_directory=PERSIST_DIR,
                                    collection_name="mrna_safety_guideline",)
    vectorstore.persist()
    return vectorstore
def query_guidelines(vectorstore, question: str, k: int = 3):
    start = time.time()
    results = vectorstore.similarity_search(question, k=k)
    elapsed = time.time() - start
    print(f"Retrieved {len(results)} chunks in {elapsed:.3f}s")
    return [r.page_content for r in results],elapsed

if __name__ == '__main__':
    vectorstore = build_index('data/mrna_safety_guidelines.txt')
    question = ["What are the storage requirements?",
                "What is the dosing guidance by age?",
                "What are the contraindications?",
                "What adverse events should be documented?",
                "What should be done after an adverse  reaction?",]
    for question in question:
        print("\nQuestion:", question)
        results, latency = query_guidelines(vectorstore, question, k=3)
        print("Top Result:", results[0])
        print("Latency:", round(latency, 4), "seconds")