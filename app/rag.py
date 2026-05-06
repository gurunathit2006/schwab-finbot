from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def build_rag_chain():
    # Step 1 - Load PDF
    loader = PyPDFLoader("data/schwab_annual_report.pdf")
    documents = loader.load()

    # Step 2 - Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    # Step 3 - Create embeddings & vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="db"
    )
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # Step 4 - Connect to local LLM
    llm = OllamaLLM(model="llama3")

    # Step 5 - Build prompt
    prompt = PromptTemplate.from_template("""
    Use the following context to answer the question.
    If you don't know, say you don't know.

    Context: {context}
    Question: {question}
    Answer:
    """)

    # Step 6 - Build chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, 
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain