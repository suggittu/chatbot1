import os
import chainlit as cl
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser


DB_DIR = "./chroma_db"
PAPERS_DIR = "./nas_papers_txt"

#vettorizzazione del testo
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2", temperature=0)

vector_store = None

def get_or_create_vector_store():
    """Carica il vector DB esistente da disco o lo crea da zero se mancante o vuoto."""
    global vector_store
    
    # 1. Ritorna l'istanza in memoria se è già stata caricata in precedenza
    if vector_store is not None:
        return vector_store
        
    # 2. Tenta il caricamento dal database persistente su disco
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        try:
            store = Chroma(
                persist_directory=DB_DIR,
                embedding_function=embeddings,
                collection_name="papers_collection"
            )
            # Verifichiamo se ci sono effettivamente dati nel DB
            db_content = store.get()
            if db_content and db_content.get("ids"):
                print(f"Trovati {len(db_content['ids'])} vettori.")
                vector_store = store
                return vector_store
                
            print("Ricreazione DB")
        except Exception as e:
            print(f"Errore nel caricamento del DB esistente ({e}). Ricreazione DB")

    if not os.path.exists(PAPERS_DIR):
        print(f"Cartella '{PAPERS_DIR}' non trovata")
        return None

    # --- MODIFICA QUI: Rimosso lo slash iniziale e aggiunto l'encoding sicuro ---
    loader = DirectoryLoader(
        PAPERS_DIR, 
        glob="*.txt",  # Usa "**/*.txt" se i file sono dentro a delle sottocartelle
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}, # Previene errori di caratteri sconosciuti su Windows
        silent_errors=True
    ) 
    documents = loader.load()
    
    if not documents:
        print("Errore nel DirectoryLoader: Nessun file letto. Controlla l'estensione dei file (es. minuscolo .txt)")
        return None  
        
    # 5. Suddivisione del testo in chunk
    print(f"Caricate con successo {len(documents)} pagine.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    print(f"Creati {len(chunks)} chunk validi.")
    
    # 6. Creazione e salvataggio del nuovo Vector Store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="papers_collection"
    )
    print("DB creato con successo!")
    return vector_store




@cl.on_chat_start
async def on_chat_start():
    # 1. Simplified initial message setup
    msg = cl.Message(content="Initializing local RAG database...")
    await msg.send()
    
    v_store = get_or_create_vector_store()
    if not v_store:
        msg.content = "❌ Error initializing database. Check your files folder."
        await msg.update()
        return
        
    retriever = v_store.as_retriever(search_kwargs={"k": 4})
    
    # 2. Cleaned up prompts
    system_prompt = (
        "You are an expert research assistant. Answer the user's question using exclusively the provided context.\n"
        "If you do not know the answer, state clearly that you cannot find it.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 3. Streamlined LCEL Chain using implicit dictionary routing
    retrieval_chain = {
        "context": (lambda x: x["input"]) | retriever,
        "input": lambda x: x["input"]
    } | {
        "context": lambda x: x["context"],
        "answer": {
            "context": lambda x: "\n\n".join(doc.page_content for doc in x["context"]),
            "input": lambda x: x["input"]
        } | prompt | llm | StrOutputParser()
    }
    
    # 4. Save to session and announce operational status
    cl.user_session.set("retrieval_chain", retrieval_chain)
    
    msg.content = "✅ Local RAG Pipeline operational! Ask me anything about your papers."
    await msg.update()