import os
import chainlit as cl

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever

# =========================
# CONFIG
# =========================

PAPERS_DIR = "./nas_papers_txt"

# Nota: Assicurati che llama3.2 abbia abbastanza contesto (context window) per il paper intero.
# Se i paper sono molto lunghi, valuta modelli con contesti nativi più ampi (es. llama3.1 o mistral).
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

bm25_retriever = None

# =========================
# INITIALIZE RETRIEVER (NO CHUNKS, WHOLE PAPERS)
# =========================

def initialize_bm25_retriever():
    global bm25_retriever

    if bm25_retriever is not None:
        return bm25_retriever

    # Check papers folder
    if not os.path.exists(PAPERS_DIR):
        print(f"Folder '{PAPERS_DIR}' not found.")
        return None

    # Load txt documents
    loader = DirectoryLoader(
        PAPERS_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True
    )

    documents = loader.load()

    if not documents:
        print("No txt files found.")
        return None

    print(f"Loaded {len(documents)} whole documents for BM25.")

    # Inizializziamo il BM25Retriever passandogli i documenti INTERI (senza TextSplitter)
    # Impostiamo k=1 per prendere SOLO il paper che fa il match migliore con le parole chiave
    bm25_retriever = BM25Retriever.from_documents(
        documents=documents,
        k=1
    )

    print("BM25 Retriever initialized successfully!")
    return bm25_retriever


# =========================
# CHAT START
# =========================

@cl.on_chat_start
async def on_chat_start():
    msg = cl.Message(content="Initializing BM25 Keyword Router...")
    await msg.send()

    retriever = initialize_bm25_retriever()

    if not retriever:
        msg.content = "❌ Error initializing BM25 Retriever. Check your papers folder."
        await msg.update()
        return

    # Salviamo il retriever nella sessione utente
    cl.user_session.set("retriever", retriever)

    msg.content = "✅ BM25 Document Router ready! I will select the best whole paper for your questions."
    await msg.update()


# =========================
# MESSAGE HANDLER
# =========================

@cl.on_message
async def on_message(message: cl.Message):
    retriever = cl.user_session.get("retriever")

    if retriever is None:
        await cl.Message(content="❌ Retriever not initialized.").send()
        return

    try:
        # =========================
        # RETRIEVE WHOLE DOCUMENT
        # =========================
        # BM25 cerca la corrispondenza delle parole chiave della query dentro i testi interi
        docs = retriever.invoke(message.content)

        if not docs:
            await cl.Message(content="❌ No relevant paper found for this query.").send()
            return

        # Recuperiamo il documento intero selezionato
        selected_doc = docs[0]
        
        # Estraiamo il nome del file dai metadati per mostrarlo all'utente
        file_name = os.path.basename(selected_doc.metadata.get('source', 'Unknown Paper'))
        context_text = selected_doc.page_content

        # =========================
        # SHOW SELECTED PAPER INFO
        # =========================
        # Avvisiamo l'utente di quale file è stato scelto in base alle sue parole chiave
        await cl.Message(
            content=f"📖 **Selected Paper:** `{file_name}`\n\n*Analyzing the entire document context...*"
        ).send()

        # =========================
        # PROMPT
        # =========================
        system_prompt = """
You are an expert research assistant.

Answer the user's question using ONLY the provided context, which is the ENTIRE research paper.
Provide a detailed and comprehensive answer based on the full document logic.

If the answer is not found in the context, say:
"I cannot find the answer in the provided documents."

Context:
{context}
"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        # =========================
        # BUILD CHAIN
        # =========================
        chain = (
            prompt
            | llm
            | StrOutputParser()
        )

        # =========================
        # GENERATE ANSWER
        # =========================
        # Inviamo l'intero testo del paper nel campo "context"
        answer = await chain.ainvoke({
            "context": context_text,
            "input": message.content
        })

        # =========================
        # SHOW ANSWER
        # =========================
        await cl.Message(
            content=f"## Answer\n\n{answer}"
        ).send()

    except Exception as e:
        await cl.Message(
            content=f"❌ Error during processing:\n\n{str(e)}"
        ).send()