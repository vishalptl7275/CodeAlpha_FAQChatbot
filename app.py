from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot import FAQChatbot

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
FAQ_PATH = BASE_DIR / "data" / "faqs.json"

app = FastAPI(title="CodeAlpha FAQ Chatbot", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

bot = FAQChatbot(FAQ_PATH)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/faqs")
def list_faqs():
    return {"faqs": bot.faqs}


@app.post("/api/chat")
def chat(req: ChatRequest):
    query = req.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    return bot.get_response(query)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
