import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "vector_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "llama-3.3-70b-versatile"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            # CORRECTED: Added 'src.' prefix to the import
            from src.data_loader import load_all_documents
            docs = load_all_documents("data/pdf_files")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        
        api_key = os.getenv("GROQ_API_KEY")
        if api_key:
            api_key = api_key.strip()
            
        self.llm = ChatGroq(
            groq_api_key=api_key, 
            model_name=llm_model,
            temperature=0.1
        )

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.retrieve(query, top_k=top_k)
        
        texts = [r.get("content", "") for r in results]
        context = "\n\n".join(texts)
        
        if not context:
            return "No relevant documents found."
            
        prompt = f"""Use the following context to answer the query: '{query}'
        
        Context:
        {context}
        
        Answer:"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            return f"Error: {str(e)}"

if __name__ == "__main__":
    rag_search = RAGSearch()
    user_query = "What is Perfume Expert System?"
    summary = rag_search.search_and_summarize(user_query, top_k=3)
    print("\nResult:", summary)