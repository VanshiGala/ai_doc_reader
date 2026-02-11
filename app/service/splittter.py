def split_text(text, chunk_size=500,overlap=100):
    chunk=[]
    start=0

    while start < len(text):
        end=start+chunk_size
        chunk.append(text[start:end])
        start=end-overlap
    return chunk


















#Chunking is critical because:
#Embedding models have token limits
#LLMs have context limits
#Smaller chunks improve retrieval precision