import os
from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader

def load_all_documents(data_dir: str) -> List[Any]:
    data_path = Path(data_dir).resolve()
    documents = []

    # Find all PDF files (handles .pdf and .PDF extensions)
    pdf_files = []
    for ext in ['*.pdf', '*.PDF']:
        pdf_files.extend(list(data_path.glob(f'**/{ext}')))
    
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load PDF {pdf_file.name}: {e}")

    return documents

if __name__ == "__main__":
    docs = load_all_documents("data")
    if docs:
        print(f"Successfully loaded {len(docs)} PDF pages.")
        print("Metadata example:", docs[0].metadata)