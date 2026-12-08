from dotenv import load_dotenv
import os

from pinecone import Pinecone, ServerlessSpec 

load_dotenv()

if __name__ == "__main__":
    # Initialize Pinecone
    pinecone = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    index_name = os.environ["PINECONE_INDEX_NAME"]
    
    if pinecone.has_index(index_name):
        print(f"Index '{index_name}' already exists.")
        pinecone.delete_index(index_name)

    pinecone.create_index(
        name=index_name,
        vector_type="dense",
        dimension=3072,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created successfully.")

