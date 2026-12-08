import os
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from groq import Groq

# 1. CONFIGURACIÓN DE PÁGINA Y CARGA DE ARTEFACTOS
# ==============================================================================
st.set_page_config(
    page_title="Alerta Fitosanitaria IA | Maíz Blanco Sinaloa",
    page_icon="🌽",
    layout="wide",
)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_cogollero_rf.pkl")

@st.cache_data
def cargar_datos():
    perfiles = pd.read_csv("perfil_municipal_sinaloa.csv", dtype={"CVEGEO": str})
    historico = pd.read_csv("dataset_maestro_ventana_critica.csv", dtype={"CVEGEO": str})
    return perfiles, historico

modelo_rf = cargar_modelo()
df_perfiles, df_historico = cargar_datos()

# 2. FUNCIONES DE CLIMA (OPEN-METEO) Y DETECCIÓN DINÁMICA EN GROQ
# ==============================================================================
@st.cache_data(ttl=3600)
def obtener_clima_open_meteo(lat: float, lon: float, dias_siembra: int) -> tuple[dict, pd.DataFrame]:
    """Consulta historial reciente + pronóstico a 14 días y calcula GDD diarios."""
    dias_pasados = max(1, min(int(dias_siembra), 92))
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        "past_days": dias_pasados,
        "forecast_days": 14,
        "timezone": "America/Mazatlan",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    diario = resp.json()["daily"]

    df_dias = pd.DataFrame({
        "Fecha": pd.to_datetime(diario["time"]),
        "TMAX": np.array(diario["temperature_2m_max"], dtype=float),
        "TMIN": np.array(diario["temperature_2m_min"], dtype=float),
        "PRECIP": np.array(diario["precipitation_sum"], dtype=float),
    })

    # Cálculo biológico idéntico al entrenamiento (Tbase = 10°C, Ttecho = 35°C)
    tmax_bio = df_dias["TMAX"].clip(lower=10.0, upper=35.0)
    tmin_bio = df_dias["TMIN"].clip(lower=10.0, upper=35.0)
    df_dias["GDD_diario"] = (((tmax_bio + tmin_bio) / 2.0) - 10.0).clip(lower=0.0)
    df_dias["GDD_acumulado"] = df_dias["GDD_diario"].cumsum()

    dias_optimos = int(((df_dias["TMAX"] <= 34.0) & (df_dias["TMIN"] >= 14.0)).sum())

    resumen = {
        "gdd_ventana": float(df_dias["GDD_diario"].sum()),
        "dias_optimos_ventana": dias_optimos,
        "lluvia_ventana_mm": float(df_dias["PRECIP"].sum()),
        "tmax_ventana": float(df_dias["TMAX"].mean()),
        "tmin_ventana": float(df_dias["TMIN"].min()),
    }
    return resumen, df_dias

def detectar_modelos_chat_groq(client: Groq) -> list[str]:
    """Consulta la API de Groq y devuelve una lista ordenada de modelos LLM de chat activos."""
    modelos_disponibles = client.models.list().data

    # Solo conservar familias de modelos de texto/chat (descarta whisper, orpheus/tts, guard, etc.)
    familias_chat = ("llama", "qwen", "gemma", "deepseek", "mixtral", "gpt-oss")
    excluidos = ("whisper", "guard", "orpheus", "tts", "playai", "distil")

    candidatos = [
        m.id
        for m in modelos_disponibles
        if getattr(m, "active", True)
        and any(fam in m.id.lower() for fam in familias_chat)
        and not any(exc in m.id.lower() for exc in excluidos)
    ]

    if not candidatos:
        raise RuntimeError("No se encontraron modelos de texto activos en tu cuenta de Groq.")

    # Ordenar priorizando modelos de propósito general de alta calidad
    preferidos = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
    ]
    ordenados = [p for p in preferidos if p in candidatos]
    resto = [c for c in candidatos if c not in ordenados]
    return ordenados + resto

def generar_recomendaciones_groq(api_key: str, datos_eval: dict) -> tuple[str, str]:
    """Genera recomendaciones estratégicas y de impacto social usando el modelo activo."""
    client = Groq(api_key=api_key)
    modelos_candidatos = detectar_modelos_chat_groq(client)

    prompt = f"""
    Eres un asesor experto en sanidad vegetal, economía agrícola y desarrollo rural en Sinaloa, México.
    Analiza el siguiente diagnóstico generado por nuestro modelo Random Forest para gusano cogollero
    (Spodoptera frugiperda) en maíz blanco bajo riego:

    - Municipio: {datos_eval['municipio']}
    - Probabilidad de brote (predict_proba): {datos_eval['probabilidad']:.1f}%
    - Nivel de riesgo: {datos_eval['nivel_riesgo']}
    - Grados-Día acumulados (GDD): {datos_eval['gdd']:.1f} ({datos_eval['generaciones']:.2f} generaciones potenciales)
    - Días térmicos óptimos para la plaga: {datos_eval['dias_optimos']} días
    - Temperatura máxima promedio / mínima extrema: {datos_eval['tmax']:.1f}°C / {datos_eval['tmin']:.1f}°C
    - Lluvia acumulada en ventana: {datos_eval['lluvia']:.1f} mm
    - Densidad de siembra local: {datos_eval['densidad']:.3f} ha/ha

    Redacta una respuesta estructurada y concreta en español con estas dos secciones exactas:
    1. **Estrategia Fitosanitaria y Operativa en Campo:** Acciones inmediatas de muestreo en cogollo, umbrales económicos de intervención y manejo integrado según el nivel de riesgo detectado.
    2. **Impacto Social, Económico y Ambiental:** Cómo esta alerta temprana protege el ingreso de los productores sinaloenses, reduce aplicaciones innecesarias de insecticidas de amplio espectro, cuida a los polinizadores y fortalece la seguridad alimentaria regional.
    """

    ultimo_error = None
    for modelo_activo in modelos_candidatos:
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "Responde de forma técnica, clara y orientada a la toma de decisiones."},
                    {"role": "user", "content": prompt},
                ],
                model=modelo_activo,
                temperature=0.3,
                max_tokens=900,
            )
            return modelo_activo, chat_completion.choices[0].message.content
        except Exception as e:
            ultimo_error = e
            continue

    raise RuntimeError(f"Ningún modelo candidato pudo responder. Último error: {ultimo_error}")
# 3. BARRA LATERAL (CONTROLES DEL USUARIO)
# ==============================================================================
st.sidebar.header("⚙️ Parámetros de Evaluación")

# Intentar cargar GROQ_API_KEY desde .streamlit/secrets.toml o variable de entorno
try:
    api_key_guardada = st.secrets.get("GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
except Exception:
    api_key_guardada = os.getenv("GROQ_API_KEY", "")

if api_key_guardada:
    groq_api_key = api_key_guardada
    st.sidebar.success("🔑 Groq API Key cargada")
else:
    groq_api_key = st.sidebar.text_input(
        "Groq API Key",
        type="password",
        help="Configura GROQ_API_KEY en .streamlit/secrets.toml o ingrésala aquí.",
    )

municipios_lista = sorted(df_perfiles["Nommunicipio"].unique().tolist())
municipio_sel = st.sidebar.selectbox("Municipio de Sinaloa", municipios_lista, index=0)
perfil_mun = df_perfiles[df_perfiles["Nommunicipio"] == municipio_sel].iloc[0]

modo_datos = st.sidebar.radio(
    "Fuente de datos climáticos",
    ["🌐 Clima Real + Pronóstico (Open-Meteo)", "🎛️ Simulador Manual (Escenarios)"],
)

df_clima_diario = None

if "Open-Meteo" in modo_datos:
    dias_siembra = st.sidebar.slider("Días transcurridos desde la siembra", 15, 92, 60)
    try:
        clima_actual, df_clima_diario = obtener_clima_open_meteo(
            float(perfil_mun["lat"]), float(perfil_mun["lon"]), dias_siembra
        )
    except Exception as e:
        st.error(f"Error al consultar Open-Meteo: {e}")
        st.stop()
else:
    st.sidebar.caption("Ajusta las variables para simular olas de calor o ventanas críticas:")
    clima_actual = {
        "gdd_ventana": st.sidebar.slider("Grados-Día acumulados (GDD)", 600.0, 1600.0, 1220.0, 10.0),
        "dias_optimos_ventana": st.sidebar.slider("Días térmicos óptimos", 10, 100, 62),
        "lluvia_ventana_mm": st.sidebar.slider("Lluvia acumulada (mm)", 0.0, 300.0, 25.0, 5.0),
        "tmax_ventana": st.sidebar.slider("Temperatura máxima promedio (°C)", 22.0, 36.0, 29.5, 0.5),
        "tmin_ventana": st.sidebar.slider("Temperatura mínima extrema (°C)", 0.0, 18.0, 9.5, 0.5),
    }

# 4. PREDICCIÓN CON RANDOM FOREST (predict_proba)
# ==============================================================================
X_input = pd.DataFrame([{
    "gdd_ventana": clima_actual["gdd_ventana"],
    "dias_optimos_ventana": clima_actual["dias_optimos_ventana"],
    "lluvia_ventana_mm": clima_actual["lluvia_ventana_mm"],
    "tmax_ventana": clima_actual["tmax_ventana"],
    "tmin_ventana": clima_actual["tmin_ventana"],
    "densidad_siembra": float(perfil_mun["densidad_siembra"]),
    "densidad_vecinos": float(perfil_mun["densidad_vecinos"]),
    "siniestro_anio_previo": float(perfil_mun["siniestro_anio_previo"]),
    "siniestro_vecinos_previo": float(perfil_mun["siniestro_vecinos_previo"]),
}])

probabilidades = modelo_rf.predict_proba(X_input)[0]
prediccion_clase = int(modelo_rf.predict(X_input)[0])
prob_riesgo_pct = float(probabilidades[1] * 100.0)
generaciones_est = clima_actual["gdd_ventana"] / 400.0

if prob_riesgo_pct >= 65:
    nivel_texto = "RIESGO ALTO"
    color_estado = "inverse"
elif prob_riesgo_pct >= 35:
    nivel_texto = "RIESGO MODERADO"
    color_estado = "normal"
else:
    nivel_texto = "RIESGO BAJO"
    color_estado = "off"

# 5. INTERFAZ PRINCIPAL: TARJETAS VISUALES (st.metric) Y GRÁFICAS
# ==============================================================================
st.title("🌽 Sistema Inteligente de Alerta Fitosanitaria — Sinaloa")
st.markdown(
    f"Evaluación predictiva de **gusano cogollero** (*Spodoptera frugiperda*) en maíz blanco para **{municipio_sel}** "
    f"(Coordenadas: `{perfil_mun['lat']}, {perfil_mun['lon']}`)."
)

# Fila de 4 tarjetas visuales st.metric
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        label="Probabilidad de Brote (Clase 1)",
        value=f"{prob_riesgo_pct:.1f}%",
        delta=nivel_texto,
        delta_color=color_estado,
    )
with col2:
    st.metric(
        label="Grados-Día Acumulados (GDD)",
        value=f"{clima_actual['gdd_ventana']:.0f} GDD",
        delta=f"{generaciones_est:.2f} generaciones",
    )
with col3:
    st.metric(
        label="Días Óptimos para Plaga",
        value=f"{clima_actual['dias_optimos_ventana']} días",
        delta=f"Tmax prom: {clima_actual['tmax_ventana']:.1f}°C",
    )
with col4:
    st.metric(
        label="Densidad de Siembra Local",
        value=f"{perfil_mun['densidad_siembra']:.3f}",
        delta=f"Vecinos: {perfil_mun['densidad_vecinos']:.3f}",
    )

st.divider()

# Sección de Gráficas
graf_col1, graf_col2 = st.columns([3, 2])

with graf_col1:
    if df_clima_diario is not None:
        st.subheader("📈 Acumulación Térmica Diaria (Open-Meteo)")
        chart_df = df_clima_diario.set_index("Fecha")[["GDD_acumulado", "TMAX", "TMIN"]]
        st.line_chart(chart_df)
    else:
        st.subheader(f"📊 Historial de GDD en Ventana Crítica — {municipio_sel}")
        hist_mun = df_historico[df_historico["Nommunicipio"] == municipio_sel].sort_values("Anio")
        st.bar_chart(hist_mun.set_index("Anio")["gdd_ventana"])

with graf_col2:
    st.subheader("🎯 Distribución de Probabilidad (predict_proba)")
    df_probs = pd.DataFrame({
        "Escenario": ["0 - Riesgo Bajo / Controlado", "1 - Alerta de Brote Alto"],
        "Probabilidad (%)": [round(probabilidades[0] * 100, 2), round(probabilidades[1] * 100, 2)],
    }).set_index("Escenario")
    st.bar_chart(df_probs)
    st.caption(
        f"Predicción binaria del clasificador: **Clase {prediccion_clase}** "
        f"(Umbral de decisión estándar: 50%)."
    )

st.divider()

# 6. INTEGRACIÓN CON GROQ API (DETECCIÓN DINÁMICA DE MODELO)
# ==============================================================================
st.subheader("🤖 Asesor Estratégico e Impacto Social (Groq AI)")

if st.button("Generar Diagnóstico y Plan de Acción con IA", type="primary"):
    if not groq_api_key:
        st.warning("⚠️ Ingresa tu **Groq API Key** en el panel lateral izquierdo para activar el asistente.")
    else:
        with st.spinner("Detectando modelo activo en Groq y generando recomendaciones..."):
            try:
                datos_para_ia = {
                    "municipio": municipio_sel,
                    "probabilidad": prob_riesgo_pct,
                    "nivel_riesgo": nivel_texto,
                    "gdd": clima_actual["gdd_ventana"],
                    "generaciones": generaciones_est,
                    "dias_optimos": clima_actual["dias_optimos_ventana"],
                    "tmax": clima_actual["tmax_ventana"],
                    "tmin": clima_actual["tmin_ventana"],
                    "lluvia": clima_actual["lluvia_ventana_mm"],
                    "densidad": float(perfil_mun["densidad_siembra"]),
                }
                modelo_usado, respuesta_ia = generar_recomendaciones_groq(groq_api_key, datos_para_ia)
                st.success(f"✅ Modelo activo detectado dinámicamente en Groq: `{modelo_usado}`")
                st.markdown(respuesta_ia)
            except Exception as e:
                st.error(f"No se pudo conectar con Groq API: {e}")