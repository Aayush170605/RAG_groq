import os
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

os.environ["TOKENIZERS_PARALLELISM"] = "false"
def main():
    # 1. Configuration
    persist_dir = "faiss_store"
    data_dir = "data"
    
    # 2. Initialize Vector Store
    # This checks if the store already exists on disk
    store = FaissVectorStore(persist_dir)
    
    # Path to check for existence
    index_file = os.path.join(persist_dir, "faiss.index")

    if not os.path.exists(index_file):
        print("[INFO] Vector store not found. Building from documents...")
        docs = load_all_documents(data_dir)
        store.build_from_documents(docs)
        print("[INFO] Vector store built and saved.")
    else:
        print("[INFO] Loading existing vector store...")
        store.load()

    # 3. Initialize RAG Search
    # Note: RAGSearch typically handles its own internal loading, 
    # but here we ensure the data is ready first.
    rag_search = RAGSearch()
    
    # 4. Interactive Query Loop
    print("\n--- RAG Search System Ready ---")
    while True:
        query = input("\nEnter your question (or type 'exit' to quit): ")
        if query.lower() in ['exit', 'quit']:
            break
            
        if query.strip():
            summary = rag_search.search_and_summarize(query, top_k=3)
            print("\nSummary:", summary)

if __name__ == "__main__":
    main()