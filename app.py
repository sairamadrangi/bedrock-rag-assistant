import os
import streamlit as st
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_aws.retrievers import AmazonKnowledgeBasesRetriever

# 1. Load your .env file and remove the conflicting API key
load_dotenv(r"c:\AWS BedrockRAG\.env", override=True)
os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)

# 2. Setup Retriever (Knowledge Base)
retriever = AmazonKnowledgeBasesRetriever(
    knowledge_base_id=os.getenv("KB_ID"),
    retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 4}},
    region_name="ap-southeast-2",
)

# 3. Setup LLM (Amazon Nova Lite) with temperature=0.0 for strict answers
llm = ChatBedrockConverse(
    model="apac.amazon.nova-lite-v1:0",
    region_name="ap-southeast-2",
    temperature=0.0,
)

# 4. ask() function with greetings, goodbyes, strict RAG prompt & sources
def ask(query: str) -> str:
    clean = query.strip().lower().strip("!?.,")

    # Handle small greetings
    greetings = {"hi", "hello", "hey", "hii", "hi there", "good morning", "good afternoon", "good evening"}
    if clean in greetings:
        return "Hello! 😊 I'm your Bedrock RAG Assistant. Ask me anything from your uploaded documents!"

    # Handle goodbyes
    goodbyes = {"bye", "goodbye", "see you", "see ya", "take care", "good night"}
    if clean in goodbyes:
        return "Goodbye! 👋 Have a great day, and feel free to come back anytime."

    # Retrieve relevant chunks from Bedrock Knowledge Base
    chunks = retriever.invoke(query)
    context = "\n".join(chunk.page_content for chunk in chunks)

    prompt = f"""
    You are a strict document Q&A assistant.
    Answer the question using ONLY the facts explicitly stated in the Context below.
    Do NOT use your own general knowledge or outside information.
    If the answer is not present in the Context, reply ONLY with:
    "I cannot find this information in the provided documents."

    Context:
    {context}

    Question: {query}
    """
    res = llm.invoke(prompt)

    # Hide sources if the document didn't contain the answer
    if "cannot find this information" in res.content.lower():
        return res.content

    # Collect unique file names and page numbers for relevant chunks
    sources = []
    for chunk in chunks:
        meta = chunk.metadata
        if meta.get("score", 0) < 0.45:
            continue
        s3_uri = meta.get("location", {}).get("s3Location", {}).get("uri", "")
        file_name = os.path.basename(s3_uri) if s3_uri else "Unknown file"
        page_num = meta.get("source_metadata", {}).get(
            "x-amz-bedrock-kb-document-page-number"
        )
        src = f"{file_name} (Page {int(page_num)})" if page_num is not None else file_name
        if src not in sources:
            sources.append(src)

    if sources:
        source_text = "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)
        return res.content + source_text

    return res.content

# 5. Simple Streamlit UI
st.set_page_config(page_title="Bedrock RAG Assistant", page_icon="📚")
st.title("📚 Bedrock RAG Assistant")
st.write("Ask anything from your S3 Knowledge Base documents.")

# Keep chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input box
query = st.chat_input("Ask a question...")

if query:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    # Get and show AI answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(query)
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})