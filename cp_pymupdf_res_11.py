import os
import chainlit as cl

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever

# =========================
# CONFIG
# =========================

DB_DIR = "./chroma_db"
PAPERS_DIR = "./nas_papers_txt"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

vector_store = None


# =========================
# VECTOR STORE
# =========================

def get_or_create_vector_store():

    global vector_store

    if vector_store is not None:
        return vector_store

    # Load existing DB
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):

        try:
            store = Chroma(
                persist_directory=DB_DIR,
                embedding_function=embeddings,
                collection_name="papers_collection"
            )

            db_content = store.get()

            if db_content and db_content.get("ids"):

                print(f"Loaded {len(db_content['ids'])} vectors.")

                vector_store = store
                return vector_store

            print("DB empty. Rebuilding...")

        except Exception as e:

            print(f"Error loading DB: {e}")
            print("Rebuilding DB...")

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

    print(f"Loaded {len(documents)} documents.")

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=6000,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # Create DB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="papers_collection"
    )

    print("Chroma DB created successfully!")

    return vector_store


# =========================
# CHAT START
# =========================

@cl.on_chat_start
async def on_chat_start():

    msg = cl.Message(content="Initializing local RAG database...")
    await msg.send()

    v_store = get_or_create_vector_store()

    if not v_store:

        msg.content = "❌ Error initializing DB."
        await msg.update()
        return

    retriever = v_store.as_retriever(search_kwargs={"k": 1})

    # Save retriever
    cl.user_session.set("retriever", retriever)

    msg.content = "✅ Local RAG ready!"
    await msg.update()


# =========================
# MESSAGE HANDLER
# =========================

@cl.on_message
async def on_message(message: cl.Message):

    retriever = cl.user_session.get("retriever")

    if retriever is None:

        await cl.Message(
            content="❌ Retriever not initialized."
        ).send()

        return

    try:

        # =========================
        # RETRIEVE DOCUMENTS
        # =========================

        docs = retriever.invoke(message.content)

        context_text = "\n\n====================\n\n".join(
            [doc.page_content for doc in docs]
        )

        # =========================
        # SHOW CONTEXT
        # =========================

        await cl.Message(
            content=f"## Retrieved Context\n\n{context_text}"
        ).send()

        # =========================
        # PROMPT
        # =========================

        system_prompt = """
You are an expert research assistant.

Answer the user's question using ONLY the provided context.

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
            content=f"❌ Error:\n\n{str(e)}"
        ).send()