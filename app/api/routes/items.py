from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

class Item(BaseModel):
    name: str
    description: str = None

@router.get("/items")
async def get_items():
    """Lista de items de prueba"""
    return {"items": []}

@router.post("/items")
async def create_item(item: Item):
    """Crea un nuevo item"""
    return {"created": item}
