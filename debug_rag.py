import os
from backend import get_rag_chain, DB_DIR
from langchain_community.vectorstores import Chroma

def debug_system():
    """
    A simple utility script to test the RAG pipeline via the terminal.
    Useful for debugging backend logic without launching the Streamlit UI.
    """
    print("--- Debugging RAG System ---")
    
    # 1. Check Vector Store
    if not os.path.exists(DB_DIR):
        print(f"ERROR: Database directory {DB_DIR} does not exist!")
        return

    # 2. Test Queries
    queries = [
        "What holdings does Garfield portfolio have?",
        "What trades happened for HoldCo 1?"
    ]
    
    print("\n--- Running Test Queries ---")
    try:
        chain = get_rag_chain()
        
        for query in queries:
            print(f"\n--------------------------------------------------")
            print(f"Query: {query}")
            
            # Invoke the chain
            response = chain.invoke({"question": query})
            
            print(f"\nAnswer: {response['answer']}")
            
            print(f"\nSource Documents Used: {len(response.get('source_documents', []))}")
            for i, doc in enumerate(response.get('source_documents', [])):
                print(f"Source {i+1}: {doc.metadata.get('source', 'Unknown')}")
            
    except Exception as e:
        print(f"ERROR during chain execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_system()
