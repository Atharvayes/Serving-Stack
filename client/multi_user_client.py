
import os
import json
import uuid
import asyncio
from pathlib import Path
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "users.json"

VLLM_URL = os.getenv(
    "VLLM_URL",
    "http://localhost:8000/v1"
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "Qwen/Qwen2.5-7B-Instruct-AWQ"
)

MAX_TOKENS = 512

app = FastAPI(
    title="Multi-User vLLM Client",
    description="Multi-user client for vLLM inference",
    version="1.0.0"
)

# In-memory conversation storage.
# Each user has independent sessions.
user_sessions = {}

# Async HTTP client shared by requests.
http_client = None


# --------------------------------------------------
# User Management
# --------------------------------------------------

def load_users():
    if not USERS_FILE.exists():
        return {}

    with open(USERS_FILE, "r") as file:
        return json.load(file)


def save_users(users):
    with open(USERS_FILE, "w") as file:
        json.dump(users, file, indent=4)


def get_user(user_id):
    users = load_users()

    if user_id not in users:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    return users[user_id]


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50)


class ChatRequest(BaseModel):
    user_id: str
    message: str = Field(min_length=1)
    session_id: str | None = None


# --------------------------------------------------
# Application Lifecycle
# --------------------------------------------------

@app.on_event("startup")
async def startup():
    global http_client

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0)
    )


@app.on_event("shutdown")
async def shutdown():
    if http_client:
        await http_client.aclose()


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "online",
        "application": "Multi-User vLLM Client",
        "inference_endpoint": VLLM_URL
    }


# --------------------------------------------------
# Create User
# --------------------------------------------------

@app.post("/users")
async def create_user(request: UserCreate):

    users = load_users()

    for user in users.values():
        if user["username"].lower() == request.username.lower():
            raise HTTPException(
                status_code=409,
                detail="Username already exists"
            )

    user_id = str(uuid.uuid4())

    users[user_id] = {
        "username": request.username,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    save_users(users)

    user_sessions[user_id] = {}

    return {
        "user_id": user_id,
        "username": request.username,
        "message": "User created successfully"
    }


# --------------------------------------------------
# List Users
# --------------------------------------------------

@app.get("/users")
async def list_users():

    users = load_users()

    return {
        "users": [
            {
                "user_id": user_id,
                "username": details["username"]
            }
            for user_id, details in users.items()
        ]
    }


# --------------------------------------------------
# Create Conversation Session
# --------------------------------------------------

@app.post("/users/{user_id}/sessions")
async def create_session(user_id: str):

    get_user(user_id)

    if user_id not in user_sessions:
        user_sessions[user_id] = {}

    session_id = str(uuid.uuid4())

    user_sessions[user_id][session_id] = []

    return {
        "user_id": user_id,
        "session_id": session_id,
        "message": "Session created successfully"
    }


# --------------------------------------------------
# Chat
# --------------------------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):

    get_user(request.user_id)

    if request.user_id not in user_sessions:
        user_sessions[request.user_id] = {}

    sessions = user_sessions[request.user_id]

    if request.session_id is None:
        session_id = str(uuid.uuid4())
        sessions[session_id] = []
    else:
        session_id = request.session_id

        if session_id not in sessions:
            raise HTTPException(
                status_code=404,
                detail="Session not found for this user"
            )

    history = sessions[session_id]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant. "
                "Answer clearly and accurately."
            )
        }
    ]

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": request.message
    })

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7
    }

    try:
        response = await http_client.post(
            f"{VLLM_URL}/chat/completions",
            json=payload
        )

        response.raise_for_status()

        result = response.json()

        assistant_message = (
            result["choices"][0]["message"]["content"]
        )

    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=502,
            detail=f"vLLM returned an error: {error.response.text[:1000]}"
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to the vLLM inference server"
        )

    except (KeyError, IndexError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="Unexpected response from vLLM"
        )

    # Save conversation only after successful inference.
    history.extend([
        {
            "role": "user",
            "content": request.message
        },
        {
            "role": "assistant",
            "content": assistant_message
        }
    ])

    return {
        "user_id": request.user_id,
        "session_id": session_id,
        "response": assistant_message
    }


# --------------------------------------------------
# Retrieve User Conversation History
# --------------------------------------------------

@app.get("/users/{user_id}/sessions/{session_id}")
async def get_conversation(user_id: str, session_id: str):

    get_user(user_id)

    sessions = user_sessions.get(user_id, {})

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return {
        "user_id": user_id,
        "session_id": session_id,
        "history": sessions[session_id]
    }


# --------------------------------------------------
# Delete Session
# --------------------------------------------------

@app.delete("/users/{user_id}/sessions/{session_id}")
async def delete_session(user_id: str, session_id: str):

    get_user(user_id)

    sessions = user_sessions.get(user_id, {})

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    del sessions[session_id]

    return {
        "message": "Session deleted successfully"
    }


# --------------------------------------------------
# Run Application
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080
    )
