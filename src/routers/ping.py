from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/ping")
async def ping():
    return {  # fmt: skip
        "status": "OK",
        "message": "Ping-Pong! API Endpoint Detected!",
    }
