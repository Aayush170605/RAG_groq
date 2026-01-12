# RAG Search System

This project allows you to search through PDF documents using a Retrieval-Augmented Generation (RAG) pipeline. It uses FAISS for local storage and Llama 3 (via Groq) to answer questions based on the text.

## Project Structure
* `app.py`: Main interactive chat script.
* `src/`: Contains data loading, embedding, and search logic.
* `requirements.txt`: Python dependencies.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Add your Groq key to a `.env` file: `GROQ_API_KEY=your_key`
3. Place PDFs in `data/pdf_files/` and run `python app.py`.