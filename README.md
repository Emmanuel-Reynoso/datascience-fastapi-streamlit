# 🌸 Iris Classifier API

API REST con FastAPI + Interfaz Streamlit para clasificación de flores Iris.

## 🚀 Inicio Rápido

### 1. Instalar
```bash
pip install -r requirements.txt
```

### 2. Entrenar (una sola vez)
```bash
jupyter notebooks/03_model_training.ipynb
```

### 3. API (Terminal 1)
```bash
python -m uvicorn app.main:app --reload
```
📚 http://localhost:8000/docs

### 4. UI (Terminal 2)
```bash
streamlit run streamlit_app.py
```
🌐 http://localhost:8501



## 📁 Estructura

```
app/
├── api/routes/predictions.py    # Endpoints ML
├── services/prediction_service.py
├── ml/model_loader.py & preprocessor.py
└── config.py

notebooks/03_model_training.ipynb    # Entrena modelo
trained_models/model_v1.pkl & scaler.pkl
streamlit_app.py                     # Interfaz
```

## 🎯 Endpoints

- `POST /api/v1/iris-classify` - Clasificar Iris
- `POST /api/v1/predict` - Predicción genérica
- `POST /api/v1/predict-batch` - Lote
- `GET /api/v1/model-info` - Info modelo
- `GET /api/v1/health` - Health check

## 📊 Dataset Iris

- **Clases**: Setosa (0), Versicolor (1), Virginica (2)
- **Características**: sepal_length, sepal_width, petal_length, petal_width
- **Modelo**: RandomForestClassifier
