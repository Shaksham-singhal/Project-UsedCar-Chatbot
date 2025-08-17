from fastapi import FastAPI
from pydantic import BaseModel
from llm_rag import car_rag_pipeline

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.get("/")
async def root():
    return {"message": "Welcome to the Car Chatbot API!"}
@app.post("/query")
async def process_query(request: QueryRequest):
    query = request.query
    try:
        answer = car_rag_pipeline(query)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)