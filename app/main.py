from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel
from app.service.pipeline import pipeline

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask_question(request: QueryRequest):
    answer = pipeline(request.query)
    return {"answer": answer}

@app.get("/ask")
def ask_info():
    return {"message": "Use POST method to query RAG system."}

@app.get("/")
def root():
    return {"Hello"}