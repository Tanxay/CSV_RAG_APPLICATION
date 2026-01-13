import os
import pandas as pd
from dotenv import load_dotenv

# LangChain Core & Community
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.docstore.document import Document
from langchain.prompts import PromptTemplate

# Retrievers
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import FlashrankRerank
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever

# Load environment variables
load_dotenv()

# Constants
DB_DIR = "./chroma_db"
DATA_DIR = "./data"

def get_embeddings():
    """
    Initializes the embedding model.
    
    Interview Tip: We use 'all-MiniLM-L6-v2' because it offers a great balance between 
    speed and performance for English text. It maps sentences to a 384-dimensional dense vector space.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_retriever():
    """
    Constructs an advanced hybrid retrieval pipeline.
    
    Pipeline Steps:
    1. **Hybrid Search (Ensemble)**: Combines Semantic Search (ChromaDB) with Keyword Search (BM25).
       - *Why?* Semantic search finds meaning (e.g., "tech stocks" -> "Apple"), while keyword search finds exact matches (e.g., "CUSIP 123456").
    
    2. **Multi-Query Retrieval**: Uses an LLM to generate variations of the user's question.
       - *Why?* Users often phrase questions poorly. Generating variations increases the chance of hitting the right documents.
       
    3. **Re-ranking (Flashrank)**: Re-orders the retrieved documents based on relevance.
       - *Why?* Vector search is fast but approximate. A re-ranker is slower but much smarter, ensuring the best context is at the top for the LLM.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    # --- Step 1: Base Retrievers (Hybrid) ---
    
    # A. Semantic Search (Vector Store)
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    
    # B. Keyword Search (BM25)
    # We need to load all documents to build the BM25 index
    print("Loading documents for BM25 Indexing...")
    data = vectorstore.get()
    documents = data['documents']
    metadatas = data['metadatas']
    
    if not documents:
        return chroma_retriever # Fallback if empty
        
    doc_objects = []
    for i, content in enumerate(documents):
        doc_objects.append(Document(page_content=content, metadata=metadatas[i]))
        
    bm25_retriever = BM25Retriever.from_documents(doc_objects)
    bm25_retriever.k = 10
    
    # Combine them (50% Semantic, 50% Keyword)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[chroma_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )
    
    # --- Step 2: Multi-Query Retriever ---
    
    llm = ChatOpenAI(
        temperature=0,
        model_name="openai/gpt-3.5-turbo",
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1"
    )
    
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=ensemble_retriever,
        llm=llm
    )

    # --- Step 3: Re-ranking (Flashrank) ---
    
    # Uses a cross-encoder model to score relevance
    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=10)
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=multi_query_retriever
    )
    
    return compression_retriever

def ingest_data(force_reingest=False, progress_callback=None):
    """
    Ingests CSV files into the Vector Database.
    
    Process:
    1. Reads CSV files from the /data directory.
    2. Converts each row into a text document (key: value format).
    3. Embeds the text using the embedding model.
    4. Stores vectors in ChromaDB.
    """
    embeddings = get_embeddings()
    
    # Check if DB exists to avoid unnecessary work
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR) and not force_reingest:
        print("Vector store already exists. Skipping ingestion.")
        if progress_callback: progress_callback(1.0)
        return

    print("Starting ingestion...")
    csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    
    # Calculate total rows for UI progress bar
    total_rows = 0
    if progress_callback:
        print("Calculating total rows...")
        for file in csv_files:
            try:
                with open(os.path.join(DATA_DIR, file), 'r', encoding='utf-8') as f:
                    total_rows += sum(1 for _ in f) - 1 # Subtract header
            except Exception as e:
                print(f"Error reading file {file}: {e}")
    
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    current_rows_processed = 0
    
    for file in csv_files:
        file_path = os.path.join(DATA_DIR, file)
        print(f"Processing {file}...")
        
        # Read in chunks to handle large files efficiently
        chunk_size = 1000
        for chunk in pd.read_csv(file_path, chunksize=chunk_size):
            documents = []
            for _, row in chunk.iterrows():
                # Convert row to a readable string format for the LLM
                content = "\n".join([f"{col}: {val}" for col, val in row.items()])
                documents.append(Document(page_content=content, metadata={"source": file}))
            
            vectorstore.add_documents(documents)
            
            current_rows_processed += len(documents)
            if progress_callback and total_rows > 0:
                progress = min(current_rows_processed / total_rows, 1.0)
                progress_callback(progress)
                
            print(f"Processed {len(documents)} rows from {file}")

    print("Ingestion complete.")

def get_rag_chain():
    """
    Initializes the RAG (Retrieval-Augmented Generation) Chain.
    
    Components:
    - **LLM**: GPT-3.5-Turbo via OpenRouter.
    - **Retriever**: The hybrid pipeline defined above.
    - **Memory**: Stores chat history for context-aware follow-up questions.
    - **Prompt**: Instructions for the LLM.
    """
    retriever = get_retriever()
    
    llm = ChatOpenAI(
        temperature=0.1, # Low temperature for factual consistency
        model_name="openai/gpt-3.5-turbo", 
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1"
    )
    
    # Memory to remember previous interactions
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer" # Explicitly store only the answer, not source docs
    )
    
    # Prompt Template
    # We encourage the LLM to use the context but allow it to say "I don't know" if data is missing.
    template = """You are a helpful financial assistant. 
    Use the provided context (which contains rows from CSV files) to answer the user's question.
    
    The context represents financial data (Holdings, Trades, etc.).
    If the context contains relevant information, please summarize it to answer the question.
    If the context is empty or clearly irrelevant, you may say you cannot find the answer.
    
    Context:
    {context}

    Question: {question}
    
    Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"], template=template)
    
    # Create the Chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True, # Return sources for transparency
        combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return chain
