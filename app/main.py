from fastapi import FastAPI
from pydantic import BaseModel#body validation
from app.service.ollama_service import generate_response

app = FastAPI()

class QuestionRequest(BaseModel): #define expected JSON structure
    query: str

@app.post("/ask")
def ask_question(request: QuestionRequest):
    answer = generate_response(request.query)
    return {"answer": answer}
#Client → FastAPI → generate_response → Ollama → Model → FastAPI → Client

@app.get("/")
def root():
    return {"Hello"}