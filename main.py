import argparse
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from dotenv import load_dotenv
load_dotenv()

from src.fileloader import FileLoader
from src.embedding import EmbeddingManager
from src.vectorstore import VectorStore
from src.retriever import RAGRetriever
from src.model import GroqLLM
from src.model import LiteLLMProvider

def train(data_dir: str):
    print(f"Training on data from: {data_dir}")
    
    # 1. Load documents
    loader = FileLoader(data_dir)
    documents = loader.load_documents()
    
    if not documents:
        print("No documents found to train.")
        return

    # 2. Generate embeddings
    embedding_manager = EmbeddingManager()
    texts = [doc.page_content for doc in documents]
    embeddings = embedding_manager.generate_embeddings(texts)
    
    # 3. Store in vector store
    vectorstore = VectorStore()
    vectorstore.add_documents(documents, embeddings)
    print("Training complete.")

def chat(query: str) -> str:
    print(f"Chatting with query: {query}")
    
    # 1. Initialize components
    embedding_manager = EmbeddingManager()
    vectorstore = VectorStore()
    retriever = RAGRetriever(vectorstore, embedding_manager)
    # llm = GroqLLM()
    llm = LiteLLMProvider()
    
    # 2. Retrieve context
    results = retriever.retrieve(query)
    if not results:
        return "No relevant context found."
    
    context = "\n".join([r['content'] for r in results])
    # 3. Generate response
    response = llm.generate_response(query, context)
    return response

def main():
    parser = argparse.ArgumentParser(description="Traditional RAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train on data from a directory")
    train_parser.add_argument("dir", help="Directory containing documents")
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Chat with the trained data")
    chat_parser.add_argument("query", help="Query to ask")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train(args.dir)
    elif args.command == "chat":
        chat(args.query)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
