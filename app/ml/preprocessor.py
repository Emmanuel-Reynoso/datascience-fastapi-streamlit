import numpy as np
from typing import List
from app.ml.model_loader import ModelLoader

class Preprocessor:
    def __init__(self):
        self.model_loader = ModelLoader()
    
    def preprocess(self, features: List[float]) -> np.ndarray:
        """
        Preprocesa las características antes de la predicción
        
        Args:
            features: Lista de características sin procesar
            
        Returns:
            Array numpy con características procesadas
        """
        # Convertir a numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Aplicar scaler si existe
        scaler = self.model_loader.load_scaler()
        if scaler:
            features_array = scaler.transform(features_array)
        
        return features_array[0]
    
    def inverse_transform(self, predictions: np.ndarray) -> np.ndarray:
        """
        Transforma las predicciones de vuelta a la escala original si es necesario
        
        Args:
            predictions: Predicciones del modelo
            
        Returns:
            Predicciones en escala original
        """
        # Implementar si es necesario para tu caso de uso
        return predictions