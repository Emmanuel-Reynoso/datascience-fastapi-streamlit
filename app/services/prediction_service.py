from app.ml.model_loader import ModelLoader
from app.ml.preprocessor import Preprocessor

class PredictionService:
    """Servicio centralizado para predicciones"""
    
    def __init__(self):
        self.model_loader = ModelLoader()
        self.preprocessor = Preprocessor()
    
    def predict_single(self, features: list):
        """Realiza una predicción individual"""
        model = self.model_loader.load_model()
        features_processed = self.preprocessor.preprocess(features)
        
        prediction = model.predict([features_processed])[0]
        confidence = None
        
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba([features_processed])[0]
            confidence = float(max(probabilities))
        
        return {
            "prediction": int(prediction),
            "confidence": confidence,
            "raw_features": features
        }
    
    def predict_batch(self, features_list: list):
        """Realiza predicciones en lote"""
        model = self.model_loader.load_model()
        results = []
        
        for features in features_list:
            features_processed = self.preprocessor.preprocess(features)
            prediction = model.predict([features_processed])[0]
            
            confidence = None
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba([features_processed])[0]
                confidence = float(max(probabilities))
            
            results.append({
                "prediction": int(prediction),
                "confidence": confidence,
                "features": features
            })
        
        return results
    
    def get_model_info(self):
        """Obtiene información del modelo"""
        model = self.model_loader.load_model()
        
        return {
            "model_type": type(model).__name__,
            "model_path": "trained_models/model_v1.pkl",
            "has_predict_proba": hasattr(model, 'predict_proba'),
            "parameters": str(model.get_params()) if hasattr(model, 'get_params') else None
        }
