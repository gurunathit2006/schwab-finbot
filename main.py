import streamlit as st
from app.rag import build_rag_chain

st.title("Schwab Financial Assistant 🤖")
st.caption("Ask questions from Schwab's Annual Report")

# Load chain once
@st.cache_resource
def load_chain():
    return build_rag_chain()

chain = load_chain()

# Chat interface
question = st.text_input(
    "Ask a question:",
    placeholder="What was Schwab's revenue in 2023?"
)

if question:
    with st.spinner("Thinking..."):
        answer = chain.invoke(question)
    st.success(answer)