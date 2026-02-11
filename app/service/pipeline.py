# from dotenv import load_dotenv

import os

# load_dotenv()

# print("KEY DEBUG:", os.getenv("OPENAI_API_KEY"))

from openai import OpenAI 
from .embeddings import embed_text
from .vectorstore import search

#print("API KEY:", os.getenv("OPENAI_API_KEY"))
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))#initializing openai sdk

def pipeline(query: str):
    query_vector = embed_text(query)#user input -> vector representation; makes RAG work instead of keyword search
    context_docs = search(query_vector)#compare query_vector with stored doc vector and return top-k similar doc

    context = "\n".join(context_docs)#merge all doc into single string

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {query}
    """
    #only ans using the provided contect; reduce hallucination

#LLM call
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # or gpt-4o
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content
