# API Mora60

El pipeline usa los 17 predictores originales del notebook. Fue congelado como `LogisticRegression | Arboles` con los parámetros de la búsqueda Optuna. El modelo se ajusta en los meses de train; los meses recientes quedan para una sola evaluación fuera de tiempo. El umbral de alerta de 0,11 viene de OOF de train.

## Preparación

1. Coloca `ProductoNuevo.xlsx` en `data/` (o define `DATA_PATH` con su ruta).
2. Crea un entorno virtual e instala `pip install -r requirements.txt`.
3. Ejecuta `python train.py`. Esto genera `artifacts/model.joblib` y `artifacts/metadata.json`. No uses el artefacto sintético de una prueba.
4. Ejecuta `uvicorn main:app --reload` y abre `/docs`. Prueba `GET /health`, `GET /metadata` y `POST /predict`.
5. Para construir la imagen: `docker build -t mora60-api .`. El Dockerfile espera que `artifacts/` ya exista. Luego `docker run --rm -p 8080:8080 mora60-api`.

La entrada `POST /predict` es `{"instances": [{...17 variables originales...}]}`. Consulta los nombres exactos en `/metadata`. La respuesta incluye `score_mora60`, `probabilidad_mora60`, `quintil`, `decision_propuesta`, tasa histórica del quintil y una alerta de umbral separada. La decisión Q1/Q2 = Aprobar; Q3 = Aprobar con condiciones; Q4 = Revisar; Q5 = Negar.

Los cortes aproximados de la imagen son 0,074455, 0,096707, 0,123739 y 0,160517. Se usa el punto medio entre los extremos observados (redondeados a seis decimales). Los quintiles de la imagen se calcularon mezclando scores in-sample de train y scores del test temporal. Son una política ilustrativa y requieren validación fuera de muestra antes de adoptar decisiones automáticas. La salida `predict_proba` no se calibró; se debe interpretar como score de riesgo. Si se vuelve a entrenar con todos los datos, estos cortes dejan de corresponder al modelo sin recalcularlos.
