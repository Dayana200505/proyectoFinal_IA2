# proyectoFinal_IA2





mkdir proyecto_emprendimiento
cd proyecto_emprendimiento
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate

mkdir data models


proyectoFinal_IA2/
├── data/              # Los datos reales (CSV)
├── models/            # modelos guardados (.keras) y scaler
├── datos.py           # generar/cargar y preprocesar datos
├── modelo.py          # construcción de modelos
├── entrenar.py        # entrenamiento y evaluación
└── recomendar.py      # lógica de recomendación


