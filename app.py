from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from main import train, chat

# Define request model
class SearchRequest(BaseModel):
    query: str

# Lifespan for startup indexing
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Index data
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    print(f"Starting up: Indexing data from {data_dir}")
    try:
        train(data_dir)
    except Exception as e:
        print(f"Error during startup indexing: {e}")
    yield
    # Shutdown: Clean up if needed
    print("Shutting down")

app = FastAPI(lifespan=lifespan)

@app.post("/search")
async def search(request: SearchRequest):
    try:
        response = chat(request.query)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
