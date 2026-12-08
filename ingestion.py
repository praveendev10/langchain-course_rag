import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

if __name__ == "__main__":
    print("Loading documents...")
    loader = UnstructuredFileLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )
    documents = loader.load()
    print("splitting documents into chunks...")
    text_splitter=CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts=text_splitter.split_documents(documents)
    print(f"Loaded {len(texts)} chunks of text.")

    embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=1536
)
    print("Creating embeddings...")

    PineconeVectorStore.from_documents(
        texts,
        embeddings,
        index_name=os.environ["PINECONE_INDEX_NAME"],
    )
    print("Embeddings created and stored in Pinecone index.")