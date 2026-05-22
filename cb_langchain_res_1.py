import os
import chainlit as cl
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

#questa versione di langchain funziona meglio


# Configuration paths
DB_DIR = "./chroma_db"
PAPERS_DIR = "./nas_papers"

# 1. Instantiate local Ollama engines
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2", temperature=0)

# Global memory cache for our vector database reference
vector_store = None

def get_or_create_vector_store():
    """Loads existing vector db from disk, or builds it from scratch if missing."""
    global vector_store
    if vector_store is not None:
        return vector_store
        
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
            collection_name="papers_collection"
        )
        # CONTROLLO REALE: Verifichiamo se ci sono davvero dati nel DB
        db_content = vector_store.get()
        if db_content and len(db_content.get("ids", [])) > 0:
            print(f"✅ Database persistente caricato. Trovati {len(db_content['ids'])} vettori indicizzati.")
            return vector_store
        else:
            print("⚠️ Cartella DB presente ma database vuoto. Forzo la reindicizzazione...")
    

    print(f"🔍 Lettura dei PDF dalla cartella '{PAPERS_DIR}'...")
    loader = PyPDFDirectoryLoader(PAPERS_DIR, silent_errors=True) 
    documents = loader.load()
    
    if not documents:
        print("❌ ERRORE: Nessun documento trovato o i PDF non contengono testo estraibile!")
        return None  
        
    print(f"📄 Caricate con successo {len(documents)} pagine totali. Suddivisione in chunk...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # Controlliamo che i chunk estratti abbiano effettivamente del contenuto visibile
    valid_chunks = [c for c in chunks if c.page_content.strip()]
    print(f"✂️ Creati {len(valid_chunks)} chunk di testo validi. Generazione embeddings in corso su Ollama...")
    
    if not valid_chunks:
        print("❌ I chunk estratti sono vuoti. Verifica che i PDF non siano semplici immagini.")
        return None

    vector_store = Chroma.from_documents(
        documents=valid_chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="papers_collection"
    )
    print("🚀 Indicizzazione completata e salvata su disco!")
    return vector_store
        
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
            collection_name="papers_collection"
        )
        return vector_store
        
    if not os.path.exists(PAPERS_DIR):
        os.makedirs(PAPERS_DIR)
        

    loader = PyPDFDirectoryLoader(PAPERS_DIR, silent_errors=True) 
    documents = loader.load()
    
    if not documents:
        return None  
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="papers_collection"
    )
    return vector_store

@cl.on_chat_start
async def on_chat_start():
    """Triggers instantly when a new user enters the interface."""
    loading_msg = cl.Message(content="🤖 Initializing your local RAG pipeline... Parsing and indexing papers if this is your first run.")
    await loading_msg.send()
    
    v_store = get_or_create_vector_store()
    
    if v_store is None:
        loading_msg.content = f"❌ Setup Interrupted: No PDFs found. Please drop your 17 papers into the `{PAPERS_DIR}/` directory and reload."
        await loading_msg.update()
        return
        
    retriever = v_store.as_retriever(search_kwargs={"k": 4})
    
    # Define system operational guidelines to prevent AI hallucination
    system_prompt = (
        "You are an expert research assistant. Answer the user's question using exclusively the provided context from the research papers.\n"
        "If you do not know the answer or if the information is missing from the papers, state clearly that you cannot find it in the provided documents.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # --- MODERN LCEL REWRITE ---
    # This replaces the missing 'create_retrieval_chain' functions completely.
    
    def format_prompt_inputs(inputs):
        """Extracts text content from retrieved documents to fill the prompt."""
        docs = inputs["context"]
        formatted_context = "\n\n".join(doc.page_content for doc in docs)
        return {"context": formatted_context, "input": inputs["input"]}

    # Step A: Run retrieval on the incoming question string and capture the raw string
    setup_and_retrieval = RunnableParallel(
        {"context": (lambda x: x["input"]) | retriever, "input": lambda x: x["input"]}
    )
    
    # Step B: Construct a final pipeline that preserves original source docs for Chainlit
    retrieval_chain = setup_and_retrieval | {
        "context": lambda x: x["context"],  # Sent to on_message for UI side-panels
        "answer": format_prompt_inputs | prompt | llm | StrOutputParser() # Executed response
    }
    # ---------------------------
    
    cl.user_session.set("retrieval_chain", retrieval_chain)
    
    loading_msg.content = "✅ Local RAG Pipeline operational! Ask me anything about your papers."
    await loading_msg.update()

@cl.on_message
async def on_message(message: cl.Message):
    """Triggers each time the user types a message in the interface."""
    retrieval_chain = cl.user_session.get("retrieval_chain")
    
    if not retrieval_chain:
        await cl.Message(content="System initialization failure. Check your files folder.").send()
        return

    cb = cl.AsyncLangchainCallbackHandler()
    
    # Fire the modern LCEL chain execution
    response = await retrieval_chain.ainvoke({"input": message.content}, callbacks=[cb])
    
    answer = response.get("answer", "Processing error encountered.")
    source_documents = response.get("context", [])
    
    # Isolate relevant document contexts to showcase source origins in side pane
    text_elements = []
    if source_documents:
        for idx, doc in enumerate(source_documents):
            source_path = doc.metadata.get("source", "Unknown Document")
            filename = os.path.basename(source_path)
            page = doc.metadata.get("page", 0) + 1 
            
            text_elements.append(
                cl.Text(
                    name=f"📄 {filename} (Page {page})",
                    content=doc.page_content,
                    display="side"
                )
            )
            
    await cl.Message(content=answer, elements=text_elements).send()