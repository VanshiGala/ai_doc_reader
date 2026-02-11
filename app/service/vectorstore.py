import faiss#facebook ai similarity search lib 
import numpy as np#converting embeddings into req float32 array

dimension = 384  # depends on embedding model
index = faiss.IndexFlatL2(dimension)#brute force searching

documents = []
embeddings = []

def add_documents(docs, embed_function):#takes list of strings
    global documents, embeddings
    for doc in docs:
        vector = embed_function(doc)
        embeddings.append(vector)
        documents.append(doc)

    index.add(np.array(embeddings).astype("float32"))

def search(query_vector, k=3):
    if len(documents) == 0:
        return []

    D, I = index.search(np.array([query_vector]).astype("float32"), k)
    return [documents[i] for i in I[0] if i < len(documents)]
