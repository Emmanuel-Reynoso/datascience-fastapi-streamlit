import pickle
import os
from app.config import settings

class ModelLoader:
    _model = None
    _scaler = None
    
    def load_model(self):
        """Carga el modelo entrenado (singleton pattern)"""
        if self._model is None:
            model_path = settings.MODEL_PATH
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self._model = pickle.load(f)
                print(f"✅ Modelo cargado desde {model_path}")
            else:
                # Si no existe el modelo, crear uno dummy para desarrollo
                from sklearn.ensemble import RandomForestClassifier
                self._model = RandomForestClassifier()
                print("⚠️ Usando modelo dummy (entrena y guarda uno real)")
        
        return self._model
    
    def load_scaler(self):
        """Carga el scaler si existe"""
        if self._scaler is None:
            scaler_path = settings.SCALER_PATH
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self._scaler = pickle.load(f)
                print(f"✅ Scaler cargado desde {scaler_path}")
            else:
                print("⚠️ No se encontró scaler")
        
        return self._scaler
    
    def save_model(self, model, path: str = None):
        """Guarda el modelo entrenado"""
        save_path = path or settings.MODEL_PATH
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"✅ Modelo guardado en {save_path}")
    
    def save_scaler(self, scaler, path: str = None):
        """Guarda el scaler"""
        save_path = path or settings.SCALER_PATH
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        print(f"✅ Scaler guardado en {save_path}")