from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 1.x path
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import os

PDF_FOLDER = "./pdfs"
COLLECTION = "handbook"

embeddings = OllamaEmbeddings(model="nomic-embed-text")
client = QdrantClient(host="localhost", port=6333)

if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
vs = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=embeddings)

for fname in os.listdir(PDF_FOLDER):
    if not fname.endswith(".pdf"):
        continue
    print(f"Loading {fname}...")
    docs = PyPDFLoader(os.path.join(PDF_FOLDER, fname)).load()
    chunks = splitter.split_documents(docs)
    vs.add_documents(chunks)
    print(f"  added {len(chunks)} chunks")

print("Done!")