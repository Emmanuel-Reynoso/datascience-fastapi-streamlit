from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import items, predictions, health
from app.config import settings
from app.db.session import engine, Base
from app.models import database  # Import para registrar los modelos

# Crear tablas en la base de datos
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.DESCRIPTION,
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Incluir routers
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(items.router, prefix="/api/v1", tags=["Items"])
app.include_router(predictions.router, prefix="/api/v1", tags=["ML Predictions"])

@app.on_event("startup")
async def startup_event():
    print(f"\n{'='*60}")
    print(f"🚀 {settings.PROJECT_NAME} iniciado")
    print(f"{'='*60}")
    print(f"📊 Dataset: {settings.DATASET}")
    print(f"🤖 Modelo: {settings.MODEL_TYPE}")
    print(f"📁 Ruta del modelo: {settings.MODEL_PATH}")
    print(f"📚 Documentación: http://localhost:8000/docs")
    print(f"{'='*60}\n")

@app.on_event("shutdown")
async def shutdown_event():
    print("👋 Cerrando aplicación")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )