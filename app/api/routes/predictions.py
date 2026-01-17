from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List
from app.services.prediction_service import PredictionService

router = APIRouter()

# Instancia del servicio de predicciones
prediction_service = PredictionService()

class PredictionRequest(BaseModel):
    """Esquema para solicitudes de predicción"""
    features: List[float] = Field(..., description="Lista de características para la predicción")
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": [5.1, 3.5, 1.4, 0.2]
            }
        }

class PredictionResponse(BaseModel):
    """Esquema para respuestas de predicción"""
    prediction: int
    confidence: float = None
    message: str

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Realiza una predicción usando el modelo Iris
    
    El modelo clasifica flores Iris en 3 categorías:
    - 0: Iris Setosa
    - 1: Iris Versicolor  
    - 2: Iris Virginica
    
    **Parámetros esperados (4 características):**
    - sepal_length: Largo del sépalo (cm)
    - sepal_width: Ancho del sépalo (cm)
    - petal_length: Largo del pétalo (cm)
    - petal_width: Ancho del pétalo (cm)
    """
    try:
        result = prediction_service.predict_single(request.features)
        
        # Mapear número a nombre de clase
        class_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
        class_name = class_names.get(result['prediction'], "Unknown")
        
        return PredictionResponse(
            prediction=result['prediction'],
            confidence=result['confidence'],
            message=f"Predicción exitosa: Iris {class_name}"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en predicción: {str(e)}")

@router.post("/predict-batch")
async def predict_batch(requests: List[PredictionRequest]):
    """
    Realiza predicciones en lote para múltiples muestras
    
    - **requests**: Lista de solicitudes de predicción
    """
    try:
        features_list = [req.features for req in requests]
        results = prediction_service.predict_batch(features_list)
        
        class_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
        
        predictions_with_names = []
        for result in results:
            predictions_with_names.append({
                "prediction": result['prediction'],
                "class_name": class_names.get(result['prediction'], "Unknown"),
                "confidence": result['confidence'],
                "features": result['features']
            })
        
        return {
            "total": len(predictions_with_names),
            "predictions": predictions_with_names,
            "message": f"{len(predictions_with_names)} predicciones realizadas"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en predicción batch: {str(e)}")

@router.get("/model-info")
async def get_model_info():
    """Obtiene información sobre el modelo Iris entrenado"""
    try:
        info = prediction_service.get_model_info()
        
        # Agregar información específica del modelo Iris
        info["dataset"] = "Iris"
        info["classes"] = ["Setosa (0)", "Versicolor (1)", "Virginica (2)"]
        info["features"] = [
            "sepal_length (cm)",
            "sepal_width (cm)",
            "petal_length (cm)",
            "petal_width (cm)"
        ]
        info["training_notebook"] = "notebooks/03_model_training.ipynb"
        
        return info
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al obtener info: {str(e)}")

# ==================== Endpoint específico para Iris ====================

class IrisRequest(BaseModel):
    """Esquema específico para clasificación de Iris"""
    sepal_length: float = Field(..., ge=4.0, le=8.0, description="Largo del sépalo (cm)")
    sepal_width: float = Field(..., ge=2.0, le=4.5, description="Ancho del sépalo (cm)")
    petal_length: float = Field(..., ge=1.0, le=7.0, description="Largo del pétalo (cm)")
    petal_width: float = Field(..., ge=0.1, le=2.5, description="Ancho del pétalo (cm)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

class IrisResponse(BaseModel):
    """Respuesta para clasificación de Iris"""
    species: str
    class_code: int
    confidence: float = None
    measurements: dict

@router.post("/iris-classify", response_model=IrisResponse)
async def iris_classify(request: IrisRequest):
    """
    Clasifica una flor Iris basada en sus medidas
    
    Devuelve una de las 3 especies de Iris:
    - Setosa
    - Versicolor
    - Virginica
    """
    try:
        features = [
            request.sepal_length,
            request.sepal_width,
            request.petal_length,
            request.petal_width
        ]
        
        result = prediction_service.predict_single(features)
        
        species_map = {
            0: "Setosa",
            1: "Versicolor",
            2: "Virginica"
        }
        
        return IrisResponse(
            species=species_map.get(result['prediction'], "Unknown"),
            class_code=result['prediction'],
            confidence=result['confidence'],
            measurements={
                "sepal_length": request.sepal_length,
                "sepal_width": request.sepal_width,
                "petal_length": request.petal_length,
                "petal_width": request.petal_width
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Valores fuera de rango: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")
