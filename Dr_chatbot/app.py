from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI()

# Global pipeline variable
pipeline = None

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup"""
    global pipeline
    print("🔄 Initializing RAG Pipeline...")
    from pipeline import RAGPipeline
    pipeline = RAGPipeline()
    pipeline.run_pipeline("plain_text_crawled_data (1) (1).txt")
    print("✅ Server ready!")

@app.get("/")
async def read_root():
    """Serve the HTML UI"""
    return FileResponse("modern_chat.html")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint for the UI"""
    global pipeline
    try:
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Pipeline not initialized")
        answer = pipeline.chat(request.message)
        return ChatResponse(response=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)