import os
from typing import List
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_core.documents import Document

class FileLoader:
    """Handles loading files from a directory."""
    
    def __init__(self, directory_path: str):
        self.directory_path = directory_path

    def load_documents(self) -> List[Document]:
        """Loads text and PDF files from the directory."""
        documents = []
        
        # Load text files
        text_loader = DirectoryLoader(
            self.directory_path, 
            glob="**/*.txt", 
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8'}
        )
        documents.extend(text_loader.load())
        
        # Load PDF files
        pdf_loader = DirectoryLoader(
            self.directory_path, 
            glob="**/*.pdf", 
            loader_cls=PyPDFLoader
        )
        documents.extend(pdf_loader.load())
        
        print(f"Loaded {len(documents)} documents from {self.directory_path}")
        return documents
