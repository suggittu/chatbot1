import os
import chainlit as cl
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

# Configuration paths
DB_DIR = "./chroma_db"
PAPERS_DIR = "./nas_papers"

# 1. Instantiate local Ollama engines
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2", temperature=0)

# Global memory cache for vector database reference
vector_store = None

def get_or_create_vector_store():
    """Loads existing vector db from disk, or builds it from scratch if missing."""
    global vector_store
    if vector_store is not None:
        return vector_store
        
    # Load from disk if directory exists and contains data
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
            collection_name="papers_collection"
        )
        db_content = vector_store.get()
        if db_content and len(db_content.get("ids", [])) > 0:
            print(f"✅ Persistent DB loaded. Found {len(db_content['ids'])} vectors.")
            return vector_store
        print("⚠️ DB directory exists but database is empty. Forcing re-indexing...")

    # Ensure source directory exists
    if not os.path.exists(PAPERS_DIR):
        os.makedirs(PAPERS_DIR)

    print(f"🔍 Reading PDFs from '{PAPERS_DIR}'...")
    loader = PyPDFDirectoryLoader(PAPERS_DIR, silent_errors=True) 
    documents = loader.load()
    
    if not documents:
        print("❌ ERROR: No documents found or PDFs contain no extractable text!")
        return None  
        
    print(f"📄 Loaded {len(documents)} pages. Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # Filter out empty chunks
    valid_chunks = [c for c in chunks if c.page_content.strip()]
    if not valid_chunks:
        print("❌ Extracted chunks are empty. Check if PDFs are scanned images.")
        return None

    print(f"✂️ Generated {len(valid_chunks)} valid text chunks. Generating embeddings...")
    vector_store = Chroma.from_documents(
        documents=valid_chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="papers_collection"
    )
    print("🚀 Indexing complete and saved to disk!")
    return vector_store

@cl.on_chat_start
async def on_chat_start():
    """Triggers instantly when a new user enters the interface."""
    loading_msg = cl.Message(content="🤖 Initializing local RAG pipeline...")
    await loading_msg.send()
    
    v_store = get_or_create_vector_store()
    if v_store is None:
        loading_msg.content = f"❌ Setup Interrupted: No PDFs found. Please drop your files into `{PAPERS_DIR}/` and reload."
        await loading_msg.update()
        return
        
    retriever = v_store.as_retriever(search_kwargs={"k": 4})
    
    system_prompt = (
        "You are an expert research assistant. Answer the user's question using exclusively the provided context.\n"
        "If the information is missing from the papers, state clearly that you cannot find it.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # Clean, streamlined LCEL pipeline combining retrieval and extraction inline
    retrieval_chain = RunnableParallel({
        "context": (lambda x: x["input"]) | retriever, 
        "input": lambda x: x["input"]
    }) | {
        "context": lambda x: x["context"],
        "answer": (lambda x: {
            "context": "\n\n".join(doc.page_content for doc in x["context"]), 
            "input": x["input"]
        }) | prompt | llm | StrOutputParser() 
    }
    
    cl.user_session.set("retrieval_chain", retrieval_chain)
    loading_msg.content = "✅ Local RAG Pipeline operational! Ask me anything about your papers."
    await loading_msg.update()

@cl.on_message
async def on_message(message: cl.Message):
    """Triggers each time the user types a message in the interface."""
    retrieval_chain = cl.user_session.get("retrieval_chain")
    if not retrieval_chain:
        await cl.Message(content="System initialization failure.").send()
        return

    cb = cl.AsyncLangchainCallbackHandler()
    response = await retrieval_chain.ainvoke({"input": message.content}, callbacks=[cb])
    
    # Process text elements efficiently using a single list comprehension
    text_elements = [
        cl.Text(
            name=f"📄 {os.path.basename(doc.metadata.get('source', 'Unknown'))} (Page {doc.metadata.get('page', 0) + 1})",
            content=doc.page_content,
            display="side"
        )
        for doc in response.get("context", [])
    ]
            
    await cl.Message(content=response.get("answer", "Processing error."), elements=text_elements).send()