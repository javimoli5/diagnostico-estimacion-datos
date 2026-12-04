import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configuración básica de la página web
st.set_page_config(
    page_title="Diagnóstico y Estimación de Datos",
    page_icon="📊",
    layout="wide",
)

st.title("📊 ¿Sirve tu dataset para estimar? Panel interactivo")
st.write(
    "Sube un archivo **CSV** o **Excel**, elige qué columna quieres predecir y prueba "
    "cómo estima el modelo con un caso nuevo."
)


def cargar_archivo(archivo_subido, separador):
    """Lee un CSV o Excel subido desde la interfaz."""
    nombre = archivo_subido.name.lower()
    if nombre.endswith((".xls", ".xlsx")):
        return pd.read_excel(archivo_subido)

    for codificacion in ("utf-8", "latin-1", "cp1252"):
        try:
            archivo_subido.seek(0)
            return pd.read_csv(archivo_subido, sep=separador, encoding=codificacion)
        except UnicodeDecodeError:
            continue

    raise ValueError("No se pudo leer el archivo. Prueba cambiando el separador.")


# --- ZONA 1: SUBIDA DE ARCHIVO Y AJUSTES ---
col_izq, col_der = st.columns([2, 1])

with col_izq:
    archivo = st.file_uploader(
        "1. Sube tu archivo (.csv, .xlsx o .xls)",
        type=["csv", "xlsx", "xls"],
    )

with col_der:
    separador = st.selectbox(
        "Separador (solo para CSV)",
        options=[",", ";", "\t"],
        index=1,  # Por defecto ";" (muy común en España/Excel); cámbialo a "," si hace falta
        help="Si ves todas las columnas pegadas en una sola, cambia entre ',' y ';'.",
    )

if archivo is None:
    st.info("👆 Sube un archivo CSV o Excel para empezar.")
    st.stop()

try:
    df_raw = cargar_archivo(archivo, separador)
except Exception as e:
    st.error(f"Error al cargar el archivo: {e}")
    st.stop()

df_raw.columns = [str(c).strip() for c in df_raw.columns]

if df_raw.shape[1] < 2:
    st.warning(
        "El archivo parece tener menos de 2 columnas. Si es un CSV, prueba a cambiar el separador."
    )
    st.dataframe(df_raw.head(10), use_container_width=True)
    st.stop()

with st.expander("👀 Ver una muestra de tus datos originales"):
    st.dataframe(df_raw.head(10), use_container_width=True)

# --- ZONA 2: ELEGIR OBJETIVO Y TIPO DE PROBLEMA ---
st.subheader("2. ¿Qué quieres predecir?")
c1, c2 = st.columns(2)

with c1:
    columna_objetivo = st.selectbox(
        "Columna objetivo (lo que quieres estimar)",
        options=list(df_raw.columns),
        index=len(df_raw.columns) - 1,
    )

# Limpieza básica de filas vacías, duplicadas o sin objetivo
df = (
    df_raw.dropna(how="all")
    .drop_duplicates()
    .dropna(subset=[columna_objetivo])
    .reset_index(drop=True)
)

if len(df) < 15:
    st.error("Hay muy pocas filas útiles (menos de 15) tras limpiar nulos/duplicados.")
    st.stop()

y = df[columna_objetivo]
X = df.drop(columns=[columna_objetivo])

es_categorico = (
    y.dtype == "object"
    or str(y.dtype).startswith("category")
    or y.dtype == "bool"
    or (pd.api.types.is_integer_dtype(y) and y.nunique() <= 15)
)
tipo_sugerido = "clasificacion" if es_categorico else "regresion"

with c2:
    modo_elegido = st.selectbox(
        "Tipo de estimación",
        options=["auto", "clasificacion", "regresion"],
        format_func=lambda x: {
            "auto": f"Automático (detecta: {tipo_sugerido})",
            "clasificacion": "Clasificación (categorías, etiquetas o notas discretas)",
            "regresion": "Regresión (un número continuo, ej. precio o medida)",
        }[x],
    )

tipo_problema = tipo_sugerido if modo_elegido == "auto" else modo_elegido

columnas_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
columnas_categoricas = [c for c in X.columns if c not in columnas_numericas]

# --- ZONA 3: ENTRENAMIENTO Y DIAGNÓSTICO ---
st.subheader("3. Diagnóstico: ¿sirve este dataset para estimar?")

preprocesador = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputar", SimpleImputer(strategy="median")),
                ("escalar", StandardScaler()),
            ]),
            columnas_numericas,
        ),
        (
            "cat",
            Pipeline([
                ("imputar", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            columnas_categoricas,
        ),
    ],
    remainder="drop",
)

if tipo_problema == "clasificacion":
    if y.nunique() < 2:
        st.error("La columna objetivo solo tiene 1 valor distinto; no se puede clasificar.")
        st.stop()

    min_clase = y.value_counts().min()
    cv = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if min_clase >= 5
        else KFold(n_splits=3, shuffle=True, random_state=42)
    )

    modelos = {
        "Referencia (adivinar siempre el más común)": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }

    puntuaciones = {}
    for nombre, estimador in modelos.items():
        pipe = Pipeline([("prep", preprocesador), ("modelo", estimador)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        puntuaciones[nombre] = float(scores.mean() * 100)

    base = puntuaciones["Referencia (adivinar siempre el más común)"]
    mejor_modelo, mejor_pct = max(
        [(k, v) for k, v in puntuaciones.items() if "Referencia" not in k],
        key=lambda item: item[1],
    )
    ganancia = mejor_pct - base

    m1, m2, m3 = st.columns(3)
    m1.metric("Acierto estimado", f"{mejor_pct:.1f}%")
    m2.metric("Adivinando el más común", f"{base:.1f}%")
    m3.metric("Mejora gracias a los datos", f"+{ganancia:.1f} pts")

    if mejor_pct >= 80 and ganancia >= 15:
        st.success(
            f"**Veredicto: BUENO.** El modelo **{mejor_modelo}** logra un **{mejor_pct:.1f}%** de acierto "
            f"y supera claramente a adivinar a ciegas."
        )
    elif ganancia >= 8:
        st.warning(
            f"**Veredicto: MODERADO / PARCIAL.** Hay señal útil (**{mejor_pct:.1f}%** de acierto), "
            "pero conviene revisar columnas, clases desbalanceadas o falta de información."
        )
    else:
        st.error(
            f"**Veredicto: POCO FIABLE CON ESTOS DATOS.** El acierto (**{mejor_pct:.1f}%**) apenas mejora "
            "respecto a la referencia; puede haber mucho ruido o faltar variables clave."
        )

else:
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    modelos = {
        "Referencia (decir siempre la media)": DummyRegressor(strategy="mean"),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    }

    puntuaciones = {}
    for nombre, estimador in modelos.items():
        pipe = Pipeline([("prep", preprocesador), ("modelo", estimador)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="r2")
        puntuaciones[nombre] = max(0.0, float(scores.mean()) * 100)

    mejor_modelo, mejor_pct = max(
        [(k, v) for k, v in puntuaciones.items() if "Referencia" not in k],
        key=lambda item: item[1],
    )

    st.metric("Capacidad de ajuste estimada (variación explicada)", f"{mejor_pct:.1f}%")

    if mejor_pct >= 65:
        st.success(
            f"**Veredicto: BUENO.** El modelo **{mejor_modelo}** explica un **{mejor_pct:.1f}%** "
            f"de la variación de **{columna_objetivo}**."
        )
    elif mejor_pct >= 30:
        st.warning(
            f"**Veredicto: MODERADO.** Explica un **{mejor_pct:.1f}%**; sirve como estimación "
            "orientativa, pero puede tener margen de error."
        )
    else:
        st.error(
            f"**Veredicto: BAJO / RUIDOSO.** Solo explica un **{mejor_pct:.1f}%**; con estas columnas "
            "cuesta estimar bien el valor."
        )

# Entrenamos el mejor modelo con todos los datos limpios para hacer estimaciones nuevas
modelo_final = Pipeline([("prep", preprocesador), ("modelo", modelos[mejor_modelo])])
modelo_final.fit(X, y)

# --- ZONA 4: FORMULARIO INTERACTIVO PARA PROBAR UN DATO NUEVO ---
st.subheader("4. Prueba con un caso nuevo")
st.write("Rellena o ajusta los valores de abajo y pulsa **Estimar** para ver qué predice.")

with st.form("formulario_estimacion"):
    valores_introducidos = {}
    cols_form = st.columns(2)

    for idx, col in enumerate(X.columns):
        contenedor = cols_form[idx % 2]
        with contenedor:
            if col in columnas_numericas:
                mediana_val = float(X[col].median()) if not X[col].dropna().empty else 0.0
                # Usamos float para evitar problemas con decimales o enteros
                valores_introducidos[col] = st.number_input(
                    label=f"{col} (numérico)",
                    value=mediana_val,
                )
            else:
                opciones = sorted(X[col].dropna().astype(str).unique().tolist())
                if len(opciones) > 0:
                    valores_introducidos[col] = st.selectbox(
                        label=f"{col} (categoría/texto)",
                        options=opciones,
                    )
                else:
                    valores_introducidos[col] = st.text_input(label=f"{col} (texto)", value="")

    enviar = st.form_submit_button("🔮 Estimar nuevo caso")

if enviar:
    df_nuevo = pd.DataFrame([valores_introducidos])
    estimacion = modelo_final.predict(df_nuevo)[0]

    st.markdown("### Resultado de la estimación")
    if tipo_problema == "regresion":
        st.success(f"Valor estimado para **{columna_objetivo}**: **{float(estimacion):.2f}**")
    else:
        st.success(f"Estimación para **{columna_objetivo}**: **{estimacion}**")
        estimador_interno = modelo_final.named_steps["modelo"]
        if hasattr(estimador_interno, "predict_proba"):
            probs = modelo_final.predict_proba(df_nuevo)[0]
            clases = estimador_interno.classes_
            top = sorted(zip(clases, probs), key=lambda par: par[1], reverse=True)[:3]
            st.write("Probabilidades principales:")
            for clase, p in top:
                st.write(f"- **{clase}**: {p * 100:.1f}%")