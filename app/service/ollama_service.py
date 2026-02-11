import requests #HTTP library ; to send HTTP requests

OLLAMA_URL = "http://localhost:11434/api/generate"#Send a request to locally running LLM to generate text.
MODEL_NAME = "phi"  #model

def generate_response(prompt: str) -> str: #takes string input -> returns string response
    payload = {#JSON body
        "model": MODEL_NAME, #tell ollama which model to use
        "prompt": prompt,#user input
        "stream": False,#false->full res at once ; true->res comes token by token
        "options": {
        "temperature": 0.3 #control randomness
    }
    }

    response = requests.post(OLLAMA_URL, json=payload)#send req

    if response.status_code != 200:
        raise Exception(f"Ollama Error: {response.text}")

    return response.json()["response"]
