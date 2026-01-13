import streamlit as st
import os
import json
import uuid
import glob
from datetime import datetime
from backend import ingest_data, get_rag_chain

# --- Helper Functions for Chat History ---
CHAT_HISTORY_DIR = "chat_sessions"
if not os.path.exists(CHAT_HISTORY_DIR):
    os.makedirs(CHAT_HISTORY_DIR)

def save_chat_history(session_id, messages):
    """Saves the current chat history to a JSON file."""
    if not messages:
        return
    
    # Use the first user message as the title, or a default
    title = "New Chat"
    for msg in messages:
        if msg["role"] == "user":
            title = msg["content"][:30] + "..."
            break
            
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filepath = os.path.join(CHAT_HISTORY_DIR, f"{session_id}.json")
    
    data = {
        "id": session_id,
        "title": title,
        "timestamp": timestamp,
        "messages": messages
    }
    
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

def load_chat_history(session_id):
    """Loads chat history from a JSON file."""
    filepath = os.path.join(CHAT_HISTORY_DIR, f"{session_id}.json")
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
            return data["messages"]
    return []

def get_all_chat_histories():
    """Returns a list of all saved chat histories, sorted by date."""
    files = glob.glob(os.path.join(CHAT_HISTORY_DIR, "*.json"))
    histories = []
    for f in files:
        with open(f, "r") as file:
            try:
                data = json.load(file)
                histories.append({
                    "id": data["id"],
                    "title": data.get("title", "Untitled"),
                    "timestamp": data.get("timestamp", "")
                })
            except:
                pass # Skip corrupted files
    
    # Sort by timestamp descending
    histories.sort(key=lambda x: x["timestamp"], reverse=True)
    return histories

# --- Page Configuration ---
st.set_page_config(page_title="CSV RAG Chatbot", page_icon="🤖")
st.title("🤖 Chat with your CSV Data")

# --- Sidebar: Settings & Ingestion ---
with st.sidebar:
    st.header("Settings")
    
    # Button to trigger data ingestion
    # Interview Tip: Ingestion is resource-intensive, so we put it behind a button
    # rather than running it on every app reload.
    if st.button("Re-ingest Data"):
        progress_bar = st.progress(0, text="Starting ingestion...")
        
        def update_progress(progress):
            progress_bar.progress(progress, text=f"Ingesting... {int(progress*100)}%")
            
        with st.spinner("Ingesting data... This may take a while."):
            ingest_data(force_reingest=True, progress_callback=update_progress)
        
        progress_bar.empty()
        st.success("Data re-ingested successfully!")
    
    st.markdown("---")
    st.markdown("### Status")
    
    # Check if the Vector Database exists
    if os.path.exists("./chroma_db"):
        st.success("✅ Database Ready! (No need to re-ingest)")
        st.info("Click 'Re-ingest' only if you added new CSV files.")
    else:
        st.warning("⚠️ Database Missing. Please Ingest Data.")

    st.markdown("---")
    st.header("Chat Management")
    
    # New Chat / Clear Chat Button
    if st.button("➕ New Chat / Clear"):
        # Save current chat before clearing if it has messages
        if "messages" in st.session_state and st.session_state.messages:
             if "session_id" in st.session_state:
                save_chat_history(st.session_state.session_id, st.session_state.messages)
        
        # Reset session
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    # Chat History List
    st.markdown("### Previous Chats")
    histories = get_all_chat_histories()
    
    for history in histories:
        # Use a unique key for each button
        if st.button(f"{history['timestamp'][:10]} - {history['title']}", key=history['id']):
            st.session_state.session_id = history['id']
            st.session_state.messages = load_chat_history(history['id'])
            st.rerun()

# --- API Key Check ---
if not os.getenv("OPENROUTER_API_KEY"):
    st.error("Please set your OPENROUTER_API_KEY in the .env file.")
    st.stop()

# --- Session State Management ---
# Interview Tip: Streamlit reruns the entire script on every interaction.
# We use 'st.session_state' to persist variables (like chat history and the RAG chain)
# across these reruns.

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "chain" not in st.session_state:
    # Initialize the RAG chain only if the database exists
    if os.path.exists("./chroma_db"):
        with st.spinner("Loading RAG chain..."):
            st.session_state.chain = get_rag_chain()
    else:
        st.info("Please ingest data to start chatting.")

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input & Response ---
if prompt := st.chat_input("Ask a question about your data..."):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate Assistant Response
    if "chain" in st.session_state:
        with st.chat_message("assistant"):
            # Use st.status for a better "thinking" animation
            with st.status("Thinking...", expanded=True) as status:
                st.write("🔍 Searching your CSV data...")
                
                # Invoke the RAG chain
                response = st.session_state.chain.invoke({"question": prompt})
                
                st.write("💡 Generating answer...")
                status.update(label="Done!", state="complete", expanded=False)
            
            answer = response["answer"]
            st.markdown(answer)
            
            # Show Source Documents for Transparency
            # This proves the answer is grounded in real data
            with st.expander("See retrieved documents (Proof of Real-Time Retrieval)"):
                for i, doc in enumerate(response["source_documents"]):
                    st.markdown(f"**Source {i+1}:** `{doc.metadata.get('source', 'Unknown')}`")
                    st.code(doc.page_content)
        
        # 3. Save Assistant Response to History
        st.session_state.messages.append({"role": "assistant", "content": answer})
        
        # Auto-save chat history after every turn
        save_chat_history(st.session_state.session_id, st.session_state.messages)
    else:
        st.error("Chain not initialized. Please ingest data first.")
