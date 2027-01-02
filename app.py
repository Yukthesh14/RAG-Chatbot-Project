import streamlit as st

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

# PAGE CONFIG
st.set_page_config(
    page_title="RAG Q&A Chatbot",
    page_icon="🤖",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101426, #171B35, #202044);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}

.robot {
    width: 125px;
    height: 105px;
    background: linear-gradient(145deg, #6C63FF, #3730A3);
    border: 3px solid #A5B4FC;
    border-radius: 35px;
    margin: 15px auto;
    position: relative;
    box-shadow: 0 0 35px #6366F180;
}

.eyes {
    display: flex;
    justify-content: center;
    gap: 25px;
    padding-top: 30px;
}

.eye {
    width: 17px;
    height: 17px;
    background: #67E8F9;
    border-radius: 50%;
    box-shadow: 0 0 12px #67E8F9;
}

.mouth {
    width: 38px;
    height: 8px;
    border-bottom: 4px solid white;
    border-radius: 50%;
    margin: 12px auto;
}

.robot-antenna {
    width: 5px;
    height: 20px;
    background: #A5B4FC;
    position: absolute;
    top: -21px;
    left: 57px;
}

.robot-antenna:after {
    content: "";
    position: absolute;
    top: -8px;
    left: -5px;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #67E8F9;
}

.hero {
    text-align: center;
    padding: 12px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 34px;
    margin-bottom: 5px;
}

.hero p {
    color: #A5B4FC;
    font-size: 15px;
}

.info-card {
    background: #252A4A;
    border: 1px solid #454B78;
    border-radius: 14px;
    padding: 17px;
    text-align: center;
    margin-bottom: 10px;
}

.info-card h2 {
    color: #A5B4FC;
    margin: 5px;
}

.info-card p {
    color: #C4C7DB;
    margin: 0;
}

div[data-testid="stChatMessage"] {
    background: #252A4A;
    border: 1px solid #41466B;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

.stChatInput {
    border: 1px solid #7773DB;
}

section[data-testid="stSidebar"] {
    background: #11152B;
}

.stButton button {
    background: #635BDB;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    background: #8179FF;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ROBOT HEADER
st.markdown("""
<div class="hero">
    <div class="robot">
        <div class="robot-antenna"></div>
        <div class="eyes">
            <div class="eye"></div>
            <div class="eye"></div>
        </div>
        <div class="mouth"></div>
    </div>
    <h1>RAG Q&A CHATBOT</h1>
    <p>Your Intelligent Document Assistant</p>
</div>
""", unsafe_allow_html=True)


# LOAD RESOURCES
@st.cache_resource
def load_resources():

    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0
    )

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    client = QdrantClient(
        host="localhost",
        port=6333
    )

    collection = "handbook"

    if not client.collection_exists(collection):
        raise ValueError("PDF collection not found. Run ingest.py first.")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings
    )

    return llm, vector_store, client


try:
    llm, vector_store, client = load_resources()
    connection_status = True

except Exception as e:
    connection_status = False
    st.error(f"Connection error: {e}")

# INITIALIZE CHAT
if "messages" not in st.session_state:
    st.session_state.messages = []

# SIDEBAR
with st.sidebar:

    st.markdown("## 🤖 RAG Assistant")

    st.markdown("---")

    st.markdown("### System Status")

    if connection_status:
        st.success("AI Model Connected")
        st.success("Qdrant Connected")
    else:
        st.error("Connection unavailable")

    st.markdown("---")

    st.markdown("### About")

    st.write(
        "This chatbot uses Retrieval-Augmented Generation "
        "to answer questions from your PDF documents."
    )

    st.markdown("---")

    if st.button(
    "🗑️ Clear Chat",
    use_container_width=True,
    key="clear_chat"
):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Ollama • LangChain • Qdrant")



# DASHBOARD
if connection_status:

    collection_info = client.get_collection("handbook")
    chunk_count = collection_info.points_count or 0

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="info-card">
            <h2>📚</h2>
            <h2>1</h2>
            <p>PDF Collection</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <h2>🧩</h2>
            <h2>{chunk_count}</h2>
            <p>Indexed Chunks</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h2>🧠</h2>
            <h2>Llama 3.2</h2>
            <p>Language Model</p>
        </div>
        """, unsafe_allow_html=True)


st.markdown("### 💬 Chat with your documents")

st.caption(
    "Ask questions and get answers based on your indexed PDF content."
)


# DISPLAY CHAT HISTORY
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📄 View PDF Sources"):
                for source in message["sources"]:
                    st.write(source)


# CHAT INPUT
if prompt := st.chat_input("Ask your PDF anything..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    if not connection_status:
        st.error("Please check Ollama and Qdrant connections.")

    else:

        with st.chat_message("assistant"):

            with st.spinner("🤖 Robot is searching your documents..."):

                try:

                    # RETRIEVE PDF CHUNKS
                    docs = vector_store.similarity_search(
                        prompt,
                        k=4
                    )

                    if not docs:
                        reply = "I couldn't find relevant information in your PDF."
                        sources = []

                    else:

                        context = ""
                        sources = []

                        for doc in docs:

                            source = doc.metadata.get(
                                "source", "Unknown PDF"
                            )

                            page = doc.metadata.get("page")

                            page_info = (
                                f"Page {int(page) + 1}"
                                if page is not None
                                else "Page unavailable"
                            )

                            context += (
                                f"\nSource: {source}, {page_info}\n"
                                f"{doc.page_content}\n"
                            )

                            source_label = f"{source} - {page_info}"

                            if source_label not in sources:
                                sources.append(source_label)

                        # CHAT HISTORY
                        history = []

                        for message in st.session_state.messages[:-1][-6:]:

                            if message["role"] == "user":
                                history.append(
                                    HumanMessage(content=message["content"])
                                )

                            else:
                                history.append(
                                    AIMessage(content=message["content"])
                                )

                        system_prompt = f"""
You are a helpful PDF question-answering assistant.

Answer using only the retrieved PDF context.

Rules:
- Do not invent information.
- If the answer is unavailable, say you could not find it in the PDF.
- Use simple and clear English.
- Give relevant source page references when possible.

PDF CONTEXT:
{context}
"""

                        messages = [
                            SystemMessage(content=system_prompt)
                        ]

                        messages.extend(history)

                        messages.append(
                            HumanMessage(content=prompt)
                        )

                        response = llm.invoke(messages)

                        reply = response.content

                    # SHOW RESPONSE
                    st.markdown(reply)

                    if sources:
                        with st.expander("📄 View PDF Sources"):
                            for source in sources:
                                st.write(source)

                    # SAVE RESPONSE
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": reply,
                        "sources": sources
                    })

                except Exception as e:
                    st.error(f"Error: {e}")

