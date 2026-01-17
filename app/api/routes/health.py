from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
async def health_check():
    """Verifica el estado de la API"""
    return {"status": "ok", "message": "API is running"}
