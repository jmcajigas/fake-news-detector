# ============================================================
# app.py — Detector de Noticias Falsas
# ============================================================
# Bloque 1: Configuración e imports
# ============================================================

import streamlit as st
import torch
import pandas as pd
import json
from pathlib import Path
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

# Configuración de la página
st.set_page_config(
    page_title="Detector de Noticias Falsas",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Rutas de artefactos
BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CONFIG_PATH = ARTIFACTS_DIR / "config.json"
KB_PATH = ARTIFACTS_DIR / "knowledge_base.csv"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "kb_embeddings.pt"

# Cargar configuración
with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)


# ============================================================
# Bloque 2: Carga de modelos
# ============================================================

def cargar_modelos():
    """
    Carga ambos modelos usando session_state para persistencia.
    Se ejecuta una sola vez por sesion de usuario.
    """
    if "clasificador" not in st.session_state:
        with st.spinner("Cargando modelo de clasificacion..."):
            st.session_state.clasificador = pipeline(
                "text-classification",
                model=CONFIG["hf_repo"],
                tokenizer=CONFIG["hf_repo"],
                truncation=True,
                max_length=CONFIG["max_length"],
                device=-1
            )

    if "st_model" not in st.session_state:
        with st.spinner("Cargando modelo de similitud..."):
            st.session_state.st_model = SentenceTransformer(CONFIG["st_model"])
            st.session_state.kb_df = pd.read_csv(KB_PATH)
            st.session_state.kb_embeddings = torch.load(
                EMBEDDINGS_PATH,
                map_location="cpu"
            )

# ============================================================
# Bloque 3: Logica de analisis
# ============================================================

def clasificar_noticia(texto, clasificador):
    """
    Modelo 1: Clasificacion directa con RoBERTa fine-tuned.
    Retorna la etiqueta y el porcentaje de confianza.
    """
    resultado = clasificador(texto)[0]
    return {
        "label": resultado["label"],
        "confianza": round(resultado["score"] * 100, 2)
    }


def buscar_similares(texto, st_model, kb_df, kb_embeddings, top_k=5):
    """
    Modelo 2: Busqueda semantica en la base de conocimiento.
    Retorna las noticias mas similares y el veredicto por similitud.
    """
    query_embedding = st_model.encode(
        texto,
        convert_to_tensor=True,
        device="cpu"
    )

    similitudes = util.cos_sim(query_embedding, kb_embeddings)[0]
    top_resultados = torch.topk(similitudes, k=top_k)

    similares = []
    for score, idx in zip(top_resultados.values, top_resultados.indices):
        noticia = kb_df.iloc[idx.item()]
        similares.append({
            "similitud": round(score.item(), 4),
            "label": "FAKE" if noticia["label"] == 0 else "REAL",
            "texto": noticia["input_text"][:200] + "..."
        })

    proporcion_fake = sum(1 for s in similares if s["label"] == "FAKE") / len(similares)
    proporcion_real = 1 - proporcion_fake

    return {
        "similares": similares,
        "proporcion_fake": round(proporcion_fake * 100),
        "proporcion_real": round(proporcion_real * 100),
        "veredicto": "FAKE" if proporcion_fake > 0.5 else "REAL"
    }


def analizar_noticia(texto, clasificador, st_model, kb_df, kb_embeddings):
    """
    Sistema combinado: integra Modelo 1 y Modelo 2.
    """
    m1 = clasificar_noticia(texto, clasificador)
    m2 = buscar_similares(texto, st_model, kb_df, kb_embeddings)

    coinciden = m1["label"] == m2["veredicto"]
    decision_final = m1["label"]
    confianza_sistema = "Alta" if coinciden else "Moderada"

    return {
        "decision_final": decision_final,
        "confianza_sistema": confianza_sistema,
        "coincidencia": coinciden,
        "modelo_1": m1,
        "modelo_2": m2
    }


# ============================================================
# Bloque 4: Componentes de UI
# ============================================================

def render_sidebar():
    """
    Panel lateral con informacion del sistema.
    """
    with st.sidebar:
        st.title("Acerca del sistema")
        st.markdown("---")

        st.subheader("Modelos utilizados")
        st.markdown(
            """
            **Modelo 1 — Clasificacion**
            RoBERTa-base con fine-tuning sobre WELFake.
            Clasifica directamente el contenido de la noticia.

            **Modelo 2 — Similitud semantica**
            all-MiniLM-L6-v2 de Sentence Transformers.
            Compara la noticia con referencias verificadas.
            """
        )

        st.markdown("---")
        st.subheader("Dataset")
        st.markdown(
            """
            **WELFake**
            72,134 noticias etiquetadas.
            Combina 4 fuentes: Kaggle, McIntire,
            Reuters y BuzzFeed Political.
            """
        )

        st.markdown("---")
        st.subheader("Limitacion importante")
        st.markdown(
            """
            El sistema detecta patrones estilisticos
            del lenguaje periodistico. Una noticia
            redactada con estilo formal puede no ser
            detectada correctamente aunque su contenido
            sea falso.
            """
        )


def render_resultado(resultado):
    """
    Renderiza el resultado del analisis en la interfaz.
    """
    st.markdown("---")
    st.subheader("Resultado del analisis")

    # Decision final
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Decision final",
            value=resultado["decision_final"]
        )

    with col2:
        st.metric(
            label="Confianza del sistema",
            value=resultado["confianza_sistema"]
        )

    with col3:
        coincidencia = "Si" if resultado["coincidencia"] else "No"
        st.metric(
            label="Modelos coinciden",
            value=coincidencia
        )

    st.markdown("---")

    # Detalle por modelo
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.subheader("Modelo 1 — RoBERTa")
        st.markdown(f"**Prediccion:** {resultado['modelo_1']['label']}")
        st.markdown(f"**Confianza:** {resultado['modelo_1']['confianza']}%")
        st.progress(resultado["modelo_1"]["confianza"] / 100)

    with col_m2:
        st.subheader("Modelo 2 — Similitud semantica")
        st.markdown(f"**Veredicto:** {resultado['modelo_2']['veredicto']}")
        st.markdown(f"**Similares FAKE:** {resultado['modelo_2']['proporcion_fake']}%")
        st.markdown(f"**Similares REAL:** {resultado['modelo_2']['proporcion_real']}%")

    # Noticias similares
    st.markdown("---")
    st.subheader("Noticias similares encontradas")
    st.caption(
        "Las siguientes noticias de la base de conocimiento "
        "son semanticamente similares a la noticia analizada."
    )

    for i, similar in enumerate(resultado["modelo_2"]["similares"]):
        with st.expander(
            f"Noticia {i+1} — Similitud: {similar['similitud']} — {similar['label']}"
        ):
            st.write(similar["texto"])


# ============================================================
# Bloque 5: Main
# ============================================================

def main():
    st.title("Detector de Noticias Falsas")
    st.markdown(
        "Sistema de deteccion basado en dos modelos de lenguaje: "
        "clasificacion directa con RoBERTa fine-tuned y "
        "similitud semantica con Sentence Transformers."
    )

    render_sidebar()

    # Carga de modelos
    cargar_modelos()
    clasificador = st.session_state.clasificador
    st_model = st.session_state.st_model
    kb_df = st.session_state.kb_df
    kb_embeddings = st.session_state.kb_embeddings

    st.markdown("---")
    st.subheader("Ingresa la noticia a analizar")

    texto = st.text_area(
        label="Texto de la noticia",
        placeholder="Pega aqui el titulo y contenido de la noticia...",
        height=200,
        label_visibility="collapsed"
    )

    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        analizar = st.button("Analizar", use_container_width=True)
    with col_info:
        st.caption(
            "El analisis puede tomar algunos segundos "
            "dependiendo de la longitud del texto."
        )

    if analizar:
        if not texto.strip():
            st.warning("Por favor ingresa el texto de una noticia para analizar.")
        elif len(texto.split()) < 10:
            st.warning("El texto es muy corto. Ingresa al menos una oracion completa.")
        else:
            with st.spinner("Analizando noticia..."):
                resultado = analizar_noticia(
                    texto,
                    clasificador,
                    st_model,
                    kb_df,
                    kb_embeddings
                )
            render_resultado(resultado)


if __name__ == "__main__":
    main()