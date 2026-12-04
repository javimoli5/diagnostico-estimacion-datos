📊 Diagnóstico y Estimación de Datos (Panel Interactivo) 💻

Sube 📤 un archivo CSV o Excel, mira 👀 si el dataset tiene buena señal para estimar lo que buscas (con porcentaje y veredicto claro ✅) y prueba 🔮 con un caso nuevo.

🌐 1. Usar la página directamente en el navegador
Abre este enlace 🚀: https://diagnostico-estimacion-datos-nf3oh3gwgwjd5yadrn2ago.streamlit.app/
- Sube 📤 tu archivo .csv o .xlsx (puedes usar los ejemplos de sample_data/ 📁).
- Si es un CSV y las columnas salen juntas 🧩, cambia el Separador (, o ;).
- Elige 🎯 la Columna objetivo que quieres estimar.
- Revisa 📈 el porcentaje y veredicto, y rellena 📝 el formulario de abajo para probar un caso nuevo.

🖥️ 2. Ejecutarlo en tu propio ordenador

Requisitos 🐍: tener Python 3.11, 3.12 o 3.13 instalado.

Clona el repositorio 📥 y entra en la carpeta:

git clone https://github.com/javimoli5/diagnostico-estimacion-datos.git

cd diagnostico-estimacion-datos

Entra 📂 a la carpeta donde tengas descargado el proyecto:

1. Crea y activa un entorno virtual 🧪:

- Windows (PowerShell):

python -m venv .venv

.\.venv\Scripts\Activate.ps1

- MAC / Linux:

python3 -m venv .venv

source .venv/bin/activate

2. Instala las librerías 📦:

pip install -r requirements.txt

4. Arranca el panel ▶️:

streamlit run app.py
