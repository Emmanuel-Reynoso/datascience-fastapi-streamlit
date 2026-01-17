import streamlit as st
import requests
import json
import pandas as pd
from typing import List

# Configuración de la página
st.set_page_config(
    page_title="Iris Classifier - ML API",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS
st.markdown("""
    <style>
    .main {
        padding-top: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
        font-weight: bold;
    }
    .iris-card {
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .setosa { background-color: #FFE5B4; }
    .versicolor { background-color: #FFD9B3; }
    .virginica { background-color: #FFB6B6; }
    </style>
    """, unsafe_allow_html=True)

# Configuración de la API
API_URL = st.sidebar.text_input(
    "🔗 URL de la API",
    value="http://localhost:8000",
    help="URL base de la API FastAPI"
)

st.sidebar.divider()

# Título principal
st.title("🌸 Iris Classifier - FastAPI + Streamlit")
st.markdown("**Clasificación automática de flores Iris usando Machine Learning**")
st.markdown("---")

# Tabs principales
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌸 Clasificar Iris",
    "🎯 Predicción Genérica",
    "📊 Predicción en Lote",
    "ℹ️ Información del Modelo",
    "🏥 Salud de la API"
])

# ==================== TAB 1: Clasificar Iris ====================
with tab1:
    st.header("🌸 Clasificador de Flores Iris")
    st.write("Ingresa las medidas de una flor Iris para clasificarla automáticamente")
    
    st.info("""
    📋 **Iris Dataset Info:**
    - **3 Especies**: Setosa, Versicolor, Virginica
    - **4 Características**: Largo/Ancho de Sépalo y Pétalo (en cm)
    - **Modelo**: RandomForestClassifier entrenado con 150 muestras
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📏 Ingresa las medidas")
        
        sepal_length = st.slider(
            "Largo del Sépalo (cm)",
            min_value=4.0,
            max_value=8.0,
            value=5.1,
            step=0.1
        )
        
        sepal_width = st.slider(
            "Ancho del Sépalo (cm)",
            min_value=2.0,
            max_value=4.5,
            value=3.5,
            step=0.1
        )
        
        petal_length = st.slider(
            "Largo del Pétalo (cm)",
            min_value=1.0,
            max_value=7.0,
            value=1.4,
            step=0.1
        )
        
        petal_width = st.slider(
            "Ancho del Pétalo (cm)",
            min_value=0.1,
            max_value=2.5,
            value=0.2,
            step=0.1
        )
    
    with col2:
        st.subheader("🌼 Vista previa")
        
        preview_data = {
            "Característica": ["Largo Sépalo", "Ancho Sépalo", "Largo Pétalo", "Ancho Pétalo"],
            "Valor (cm)": [sepal_length, sepal_width, petal_length, petal_width]
        }
        st.dataframe(pd.DataFrame(preview_data), use_container_width=True)
    
    if st.button("🔍 Clasificar Flor Iris", use_container_width=True, key="iris_classify"):
        try:
            response = requests.post(
                f"{API_URL}/api/v1/iris-classify",
                json={
                    "sepal_length": sepal_length,
                    "sepal_width": sepal_width,
                    "petal_length": petal_length,
                    "petal_width": petal_width
                },
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                
                st.success("✅ Clasificación exitosa!", icon="✅")
                
                # Mostrar resultado con color según la especie
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Especie Detectada", data['species'])
                with col2:
                    st.metric("Código de Clase", data['class_code'])
                with col3:
                    if data['confidence']:
                        st.metric("Confianza", f"{data['confidence']:.1%}")
                    else:
                        st.metric("Confianza", "N/A")
                
                # Información adicional
                st.markdown("---")
                st.subheader("📊 Detalles de la Predicción")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Medidas de la Flor:**")
                    measurements = data['measurements']
                    for key, value in measurements.items():
                        st.write(f"- {key}: {value:.2f} cm")
                
                with col2:
                    st.write("**Información de la Especie:**")
                    species_info = {
                        "Setosa": "La más pequeña, pétalos cortos y redondeados",
                        "Versicolor": "Tamaño medio, pétalos medianos",
                        "Virginica": "La más grande, pétalos largos y puntiagudos"
                    }
                    st.info(species_info.get(data['species'], "Especie desconocida"))
            else:
                st.error(f"❌ Error: {response.status_code}")
                st.json(response.json())
        
        except requests.exceptions.ConnectionError:
            st.error(f"❌ No se puede conectar a la API en {API_URL}")
            st.info("💡 Asegúrate de que FastAPI está corriendo: `python -m uvicorn app.main:app --reload`")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ==================== TAB 2: Predicción Individual ====================
with tab2:
    st.header("Predicción Individual (Genérica)")
    st.write("Ingresa características sin procesar para realizar una predicción")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Entrada de características
        features_input = st.text_area(
            "📝 Características (separadas por comas)",
            value="5.1, 3.5, 1.4, 0.2",
            help="Ingresa valores numéricos separados por comas",
            height=100
        )
    
    with col2:
        st.write("")
        st.write("")
        predict_button = st.button("🚀 Predecir", use_container_width=True, key="single_predict")
    
    if predict_button:
        try:
            # Parsear características
            features = [float(x.strip()) for x in features_input.split(",")]
            
            # Hacer request a la API
            response = requests.post(
                f"{API_URL}/api/v1/predict",
                json={"features": features},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Mostrar resultados
                st.success("✅ Predicción exitosa", icon="✅")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Clase Predicha", f"Clase {result['prediction']}")
                with col2:
                    if result['confidence'] is not None:
                        st.metric("Confianza", f"{result['confidence']:.2%}")
                    else:
                        st.metric("Confianza", "N/A")
                with col3:
                    st.metric("Características", len(features))
                
                # Detalles
                with st.expander("📋 Detalles completos"):
                    st.json(result)
            else:
                st.error(f"❌ Error: {response.status_code}")
                st.json(response.json())
        
        except ValueError as e:
            st.error(f"❌ Error al parsear características: {str(e)}")
        except requests.exceptions.ConnectionError:
            st.error(f"❌ No se puede conectar a la API en {API_URL}")
            st.info("💡 Asegúrate de que FastAPI está corriendo: `python -m uvicorn app.main:app --reload`")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ==================== TAB 3: Predicción en Lote ====================
with tab3:
    st.header("Predicción en Lote")
    st.write("Carga múltiples características para predicciones en lote")
    
    # Opción para cargar archivo o ingresar datos manualmente
    input_method = st.radio("📥 Método de entrada:", ["Ingresar manualmente", "Cargar CSV"], horizontal=True)
    
    if input_method == "Ingresar manualmente":
        num_samples = st.number_input("Número de muestras", min_value=1, max_value=100, value=3)
        
        features_list = []
        for i in range(num_samples):
            features_str = st.text_input(
                f"Muestra {i+1}",
                value="5.1, 3.5, 1.4, 0.2" if i == 0 else "",
                key=f"batch_{i}"
            )
            if features_str:
                try:
                    features = [float(x.strip()) for x in features_str.split(",")]
                    features_list.append(features)
                except ValueError:
                    st.warning(f"⚠️ Error en muestra {i+1}")
        
        if st.button("🚀 Predecir Lote", use_container_width=True):
            if features_list:
                try:
                    requests_data = [{"features": f} for f in features_list]
                    
                    response = requests.post(
                        f"{API_URL}/api/v1/predict-batch",
                        json=requests_data,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        st.success(f"✅ {result['total']} predicciones realizadas")
                        
                        # Mostrar tabla de resultados
                        predictions_data = []
                        for i, pred in enumerate(result['predictions']):
                            predictions_data.append({
                                "Muestra": i + 1,
                                "Clase": pred['prediction'],
                                "Confianza": f"{pred['confidence']:.2%}" if pred['confidence'] else "N/A",
                                "Características": str(pred['features'])
                            })
                        
                        df = pd.DataFrame(predictions_data)
                        st.dataframe(df, use_container_width=True)
                        
                        # Descargar resultados
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Descargar resultados CSV",
                            data=csv,
                            file_name="predicciones.csv",
                            mime="text/csv"
                        )
                    else:
                        st.error(f"❌ Error: {response.status_code}")
                
                except requests.exceptions.ConnectionError:
                    st.error(f"❌ No se puede conectar a la API")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️ Por favor ingresa al menos una muestra")
    
    else:  # Cargar CSV
        uploaded_file = st.file_uploader("📄 Carga un archivo CSV", type="csv")
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Vista previa del archivo:")
                st.dataframe(df.head())
                
                if st.button("🚀 Predecir desde CSV", use_container_width=True):
                    try:
                        # Convertir filas a lista de características
                        requests_data = [{"features": row.tolist()} for _, row in df.iterrows()]
                        
                        response = requests.post(
                            f"{API_URL}/api/v1/predict-batch",
                            json=requests_data,
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            st.success(f"✅ {result['total']} predicciones realizadas")
                            
                            # Crear dataframe de resultados
                            predictions_data = []
                            for pred in result['predictions']:
                                predictions_data.append({
                                    "Clase": pred['prediction'],
                                    "Confianza": f"{pred['confidence']:.2%}" if pred['confidence'] else "N/A"
                                })
                            
                            results_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(predictions_data)], axis=1)
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Descargar resultados
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Descargar resultados con predicciones",
                                data=csv,
                                file_name="predicciones_lote.csv",
                                mime="text/csv"
                            )
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            
            except Exception as e:
                st.error(f"❌ Error al leer el archivo: {str(e)}")

# ==================== TAB 4: Información del Modelo ====================
with tab4:
    st.header("Información del Modelo")
    
    if st.button("🔄 Cargar información", use_container_width=True):
        try:
            response = requests.get(
                f"{API_URL}/api/v1/model-info",
                timeout=10
            )
            
            if response.status_code == 200:
                info = response.json()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Tipo de Modelo", info['model_type'])
                with col2:
                    st.metric("Predict Proba", "✅ Sí" if info['has_predict_proba'] else "❌ No")
                with col3:
                    st.metric("Ubicación", "trained_models/model_v1.pkl")
                
                # Mostrar parámetros
                st.subheader("📊 Parámetros del modelo")
                with st.expander("Ver parámetros"):
                    st.code(info['parameters'], language="python")
            else:
                st.error(f"❌ Error: {response.status_code}")
        
        except requests.exceptions.ConnectionError:
            st.error(f"❌ No se puede conectar a la API")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ==================== TAB 5: Salud de la API ====================
with tab5:
    st.header("Estado de la API")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🏥 Verificar salud", use_container_width=True):
            try:
                response = requests.get(
                    f"{API_URL}/api/v1/health",
                    timeout=5
                )
                
                if response.status_code == 200:
                    data = response.json()
                    st.success("✅ API operacional", icon="✅")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Estado", data['status'].upper())
                    with col2:
                        st.metric("Mensaje", data['message'])
                else:
                    st.error(f"⚠️ Estado: {response.status_code}")
            
            except requests.exceptions.ConnectionError:
                st.error(f"❌ No se puede conectar a {API_URL}")
                st.info("💡 Inicia FastAPI con: `python -m uvicorn app.main:app --reload`")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    with col2:
        if st.button("📚 Ir a documentación", use_container_width=True):
            st.info(f"📖 Documentación interactiva: [{API_URL}/docs]({API_URL}/docs)")
            st.info(f"📖 Redoc: [{API_URL}/redoc]({API_URL}/redoc)")

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: gray; font-size: 0.85rem;'>
        <p>🌸 Iris Classifier v1.0 | FastAPI + Streamlit</p>
        <p>Clasificador de flores Iris usando Machine Learning</p>
        <p><small>Notebook de entrenamiento: notebooks/03_model_training.ipynb</small></p>
    </div>
    """, unsafe_allow_html=True)
