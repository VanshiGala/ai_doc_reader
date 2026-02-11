# from dotenv import load_dotenv

import os


# load_dotenv()

# print("KEY DEBUG:", os.getenv("OPENAI_API_KEY"))

from openai import OpenAI
from .embeddings import embed_text
from .vectorstore import search


print("API KEY:", os.getenv("OPENAI_API_KEY"))
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def pipeline(query: str):
    query_vector = embed_text(query)
    context_docs = search(query_vector)

    context = "\n".join(context_docs)

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # or gpt-4o
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content
