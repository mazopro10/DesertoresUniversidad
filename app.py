
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# --- 1. Cargar el Modelo Entrenado ---
# Asegúrate de que 'modelo_desercion.pkl' esté en el mismo directorio
# o proporciona la ruta completa.
try:
    model = joblib.load('modelo_desercion.pkl')
    st.success("Modelo 'modelo_desercion.pkl' cargado exitosamente!")
except FileNotFoundError:
    st.error("Error: El archivo 'modelo_desercion.pkl' no fue encontrado. Asegúrate de que esté en la ruta correcta.")
    st.stop() # Detener la ejecución si el modelo no se carga

# --- 2. Título y Descripción de la Aplicación ---
st.set_page_config(page_title="Predicción de Deserción Estudiantil")
st.title("🎓 Sistema de Predicción de Deserción Estudiantil")
st.markdown("Utiliza los siguientes parámetros para predecir si un estudiante tiene riesgo de desertar.")

# --- 3. Sidebar para Inputs (o Layout de Columnas) ---
st.sidebar.header("Parámetros del Estudiante")

# Inputs para cada característica del modelo
edad = st.sidebar.slider("Edad", 18, 30, 22)
promedio = st.sidebar.slider("Promedio Académico (0.0 - 4.0)", 0.0, 4.0, 2.5, 0.1)
asistencia = st.sidebar.slider("Asistencia (0.0 - 1.0, 1.0 es alta)", 0.0, 1.0, 0.85, 0.05)
horas_estudio = st.sidebar.slider("Horas de Estudio por Semana", 1, 40, 15)
uso_plataforma = st.sidebar.slider("Uso de Plataforma Educativa (0.0 - 1.0, 1.0 es alto)", 0.0, 1.0, 0.7, 0.05)
materias_perdidas = st.sidebar.slider("Número de Materias Perdidas", 0, 5, 0)
nivel_socioeconomico = st.sidebar.slider("Nivel Socioeconómico (0.0 - 1.0, 1.0 es alto)", 0.0, 1.0, 0.5, 0.05)
trabaja = st.sidebar.selectbox("¿El estudiante trabaja?", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No")
acceso_internet = st.sidebar.selectbox("¿Tiene acceso a Internet?", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No")

# --- 4. Preparar Datos para Predicción ---
input_data = pd.DataFrame([{
    'edad': edad,
    'promedio': promedio,
    'asistencia': asistencia,
    'horas_estudio': horas_estudio,
    'uso_plataforma': uso_plataforma,
    'materias_perdidas': materias_perdidas,
    'nivel_socioeconomico': nivel_socioeconomico,
    'trabaja': trabaja,
    'acceso_internet': acceso_internet
}])

# --- 5. Realizar Predicción ---
st.subheader("Resultado de la Predicción")
if st.button("Predecir Deserción"):
    try:
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[:, 1][0] # Probabilidad de deserción (clase 1)

        if prediction == 1:
            st.error(f"🚨 **¡ALERTA! Alto riesgo de deserción.** (Probabilidad: {prediction_proba:.2%})")
            st.markdown("Se recomienda intervención y apoyo inmediato. Contactar con el estudiante y ofrecer recursos como asesoramiento académico, apoyo financiero o tutorías.")
        else:
            st.success(f"✅ **Bajo riesgo de deserción.** (Probabilidad: {prediction_proba:.2%})")
            st.markdown("El estudiante parece estar en buen camino. Continuar monitoreo regular.")
            
    except Exception as e:
        st.error(f"Ocurrió un error durante la predicción: {e}")

# --- 6. Información Adicional (Opcional) ---
st.markdown("---")
st.info("Esta herramienta es solo para fines predictivos y debe usarse como complemento a la evaluación profesional.")


