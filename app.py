import streamlit as st
from config import INDEX_PATH, META_PATH
from embed_index import load_or_build_index
from retriever import retrieve
from llm import answer_with_context

# Load index one time
index, metadata = load_or_build_index()

# CSS Styling
st.markdown("""
<style>
.chat-container { margin-top: 12px; }

.user-msg {
    background: #ffffff;
    padding: 10px 14px;
    border-radius: 12px;
    margin-bottom: 8px;
    border: 1px solid #d9d9d9;
    width: fit-content;
    max-width: 85%;
    color: #222;
}

.bot-msg {
    background: #d6e4ff;
    padding: 10px 14px;
    border-radius: 12px;
    margin-bottom: 8px;
    width: fit-content;
    max-width: 85%;
    color: #222;
}
</style>
""", unsafe_allow_html=True)

st.title("🤖 Real Estate Chatbot")
st.caption("Ask anything about your Real Estate PDF knowledge base.")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat Input (Replaces the form to avoid delayed reply)
query = st.chat_input("Ask your question...")

if query:
    # Add user message instantly
    st.session_state.chat_history.append({"role": "user", "content": query})

    # Generate response
    with st.spinner("Thinking..."):
        results = retrieve(query, index, metadata)
        answer = answer_with_context(query, results)

    # Store bot reply
    st.session_state.chat_history.append({"role": "bot", "content": answer})

    # Rerun to update interface instantly
    st.rerun()

# Display Chat Messages
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-msg'><b>You:</b> {msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot-msg'><b>Bot:</b> {msg['content']}</div>", unsafe_allow_html=True)
