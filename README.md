# 📚 Bedrock RAG Assistant

A chatbot that answers questions from your own documents, using Amazon Bedrock Knowledge Bases, LangChain and Streamlit.

## Features
- Answers from the documents stored in Amazon S3
- Shows source file names and page numbers (when available)
- Prompted to say when the answer is not in the documents
- Handles simple greetings and goodbyes without calling the model
- Keeps chat history on screen during the session

## Architecture
```mermaid
flowchart LR
    A[Documents in S3] --> B[Bedrock Knowledge Base<br/>default chunking]
    B --> C[Titan Text Embeddings v2]
    C --> D[(Amazon S3 Vectors)]
    U[User] --> S[Streamlit UI]
    S --> R[Retriever: top 4 chunks]
    R --> D
    R --> L[Amazon Nova Lite]
    L --> S
```

## Tech Stack
| Layer | Technology |
|---|---|
| Access | AWS IAM (user and service role) |
| Storage | Amazon S3 (`ap-southeast-2`) |
| Knowledge base | Amazon Bedrock Knowledge Bases, default chunking |
| Embeddings | Titan Text Embeddings v2 |
| Vector store | Amazon S3 Vectors |
| LLM | Amazon Nova Lite (`apac.amazon.nova-lite-v1:0`) |
| Orchestration | LangChain (`ChatBedrockConverse`, `AmazonKnowledgeBasesRetriever`) |
| Frontend | Streamlit |
| Language | Python, `python-dotenv` |

## AWS Setup
1. Create an S3 bucket in `ap-southeast-2` and upload your documents.
2. In Amazon Bedrock, create a Knowledge Base with that bucket as the data source.
3. Choose Titan Text Embeddings v2 and Amazon S3 Vectors.
4. Sync the data source.
5. Make sure your IAM user can retrieve from the Knowledge Base and invoke Nova Lite.

## Run Locally
```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env`, fill in your values, then run:
```bash
streamlit run app.py
```
## Future Improvements
- Use chat history so follow-up questions work
- Upload documents from the UI
- Add user login
