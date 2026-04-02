# Fake News Detector

Sistema de deteccion de noticias falsas basado en dos modelos de lenguaje
pre-entrenados con roles complementarios.

## Descripcion del problema

La desinformacion es uno de los problemas mas relevantes del ecosistema
digital actual. Este sistema aborda la deteccion automatica de noticias
falsas combinando clasificacion directa de contenido con busqueda de
evidencia semantica externa.

## Modelos utilizados

### Modelo 1 — RoBERTa fine-tuned
- **Base:** roberta-base (125M parametros)
- **Tarea:** Clasificacion binaria (FAKE / REAL)
- **Tecnica:** Fine-tuning supervisado sobre WELFake
- **Resultado:** 99.91% accuracy | 99.91% F1-score

RoBERTa es un modelo transformer de tipo encoder-only desarrollado por
Facebook AI. Fue pre-entrenado con 160GB de texto usando Masked Language
Modeling. El fine-tuning adapta ese conocimiento general a la tarea
especifica de deteccion de fake news.

### Modelo 2 — Sentence Transformers
- **Base:** all-MiniLM-L6-v2 (384 dimensiones)
- **Tarea:** Similitud semantica entre noticias
- **Tecnica:** Busqueda por cosine similarity sobre base de conocimiento

Convierte textos completos en vectores semanticos y los compara contra
una base de 500 noticias verificadas. Las noticias mas similares revelan
si el contenido se parece a patrones conocidos de fake o real news.

## Dataset

**WELFake** — Verma, P. K., et al. (2021). WELFake: Word Embedding over
Linguistic Features for Fake News Detection. IEEE Transactions on
Computational Social Systems.

| Caracteristica | Valor |
|---------------|-------|
| Total noticias | 72,134 |
| Clases | 0 = Fake, 1 = Real |
| Balance | 51.4% Real / 48.6% Fake |
| Fuentes | Kaggle, McIntire, Reuters, BuzzFeed Political |

## Arquitectura del sistema
```
Noticia nueva
     |
     |---> Modelo 1 (RoBERTa) ---> Clasificacion directa
     |                                      |
     |---> Modelo 2 (ST) -------> Evidencia semantica
                                            |
                                   Decision final combinada
```

## Estructura del proyecto
```
fake-news-detector/
├── artifacts/
│   ├── config.json           # Configuracion del sistema
│   ├── kb_embeddings.pt      # Embeddings precalculados
│   └── knowledge_base.csv    # Base de conocimiento verificada
├── notebooks/
│   └── training.ipynb        # Entrenamiento documentado en Colab
├── app.py                    # Aplicacion Streamlit
├── requirements.txt          # Dependencias
└── README.md
```

## Instalacion local
```bash
# Clonar repositorio
git clone https://github.com/tu_usuario/fake-news-detector.git
cd fake-news-detector

# Crear entorno virtual con UV
uv venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Mac/Linux

# Instalar dependencias
uv add -r requirements.txt

# Ejecutar aplicacion
streamlit run app.py
```

## Despliegue

La aplicacion esta desplegada en Streamlit Cloud:
[[FakeNews APP](https://fake-news-detector-uao.streamlit.app/)]

El modelo fine-tuned esta disponible en HuggingFace Hub:
[[FakeNews](https://huggingface.co/jmcajigas/roberta-fakenews-welface)]

## Limitaciones

El sistema detecta patrones estilisticos del lenguaje periodistico mas
que la veracidad factual del contenido. Una noticia redactada con estilo
formal puede clasificarse incorrectamente aunque su contenido sea falso.
Esta limitacion es inherente a cualquier sistema de deteccion de fake
news basado unicamente en texto sin verificacion factual externa.

## Stack tecnologico

- **Entrenamiento:** Google Colab (GPU T4)
- **Framework ML:** HuggingFace Transformers + PyTorch
- **Interfaz:** Streamlit
- **Gestion de dependencias:** UV

## Evaluacion con noticias externas al dataset

Al probar el sistema con noticias no pertenecientes a WELFake
se observaron inconsistencias en las predicciones. Esto confirma
la limitacion ya documentada: el modelo aprendio patrones
estilisticos de las fuentes que componen WELFake mas que
indicadores universales de desinformacion.

El Modelo 2 muestra mayor sensibilidad a esta limitacion porque
su base de conocimiento esta compuesta exclusivamente por noticias
del mismo dataset, lo que reduce su capacidad de generalizacion
a textos de fuentes externas.

Esta es una limitacion conocida en la literatura de deteccion
de fake news: los modelos entrenados en un dataset especifico
tienden a aprender caracteristicas de las fuentes mas que
del contenido en si. Para mejorar la generalizacion se
requeririan datasets mas diversos o tecnicas de domain adaptation.
