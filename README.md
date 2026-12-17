# Riesgo de mora a más de 60 días: ¿hasta dónde se puede predecir?

> **Datos sintéticos.** Los clientes de este proyecto no son reales. Los resultados ilustran un método de análisis y no deben generalizarse a una entidad o población real.

Análisis de 4.315 créditos de consumo (2017-01 a 2018-09) para estimar qué clientes caerán en mora de más de 60 días.
El objetivo no fue solo entrenar un modelo, sino averiguar **cuál es el techo de predicción con estos datos** y usar el análisis exploratorio para decidir cada experimento.

**Conclusión:** la mora se predice débilmente (ROC-AUC cercano a 0,60). El modelo puede señalar un grupo de mayor riesgo para revisión humana, pero **no debe aprobar ni rechazar créditos automáticamente**.

## Resultados

Regresión logística. Entrenamiento de 2017-01 a 2017-11 (3.465 clientes, 414 en mora) y prueba de 2017-12 a 2018-08 (813 clientes, 90 en mora).

| Métrica | Validación temporal | Prueba (IC 95 %) |
|---|---|---|
| ROC-AUC | 0,614 | 0,604 (0,542 a 0,663) |
| PR-AUC (sin modelo: 0,121 y 0,111) | 0,179 | 0,157 (0,121 a 0,218) |
| KS | 0,221 | 0,205 (0,126 a 0,323) |
| Gini | 0,229 | 0,208 (0,084 a 0,327) |

| Grupo de riesgo | % de clientes | Mora en validación | Mora en prueba |
|---|---|---|---|
| Bajo (Q1 a Q3) | 60 % | 8,8 % | 8,2 % |
| Medio (Q4) | 20 % | 13,3 % | 12,3 % |
| Alto (Q5) | 20 % | 20,7 % | 18,4 % |

Se usan tres grupos porque el modelo no distingue entre los tres primeros quintiles. Esta agrupación se definió después de ver la prueba, así que su última columna es descriptiva.

## Cómo el EDA guio el trabajo

- **No había celdas vacías, pero sí faltantes disfrazados:** inquilinos con arriendo 0 y clientes con experiencia financiera y 0 meses en el sistema.
- **`PORCEND` no era un porcentaje de endeudamiento.** Es exactamente un monto en miles dividido entre 0,67 × ingresos.
- **El último mes no estaba maduro:** en septiembre de 2018 nadie había tenido tiempo de llegar a 60 días. Se excluyó.
- **Ninguna variable separaba por sí sola** (AUC individual máxima de 0,59), el primer aviso de un techo bajo.

## Por qué parece un techo

- Logística, Random Forest y LightGBM rinden casi igual (0,59 a 0,61).
- Pasar de la mitad a todos los clientes sube el ROC-AUC de 0,604 a 0,618: la curva casi se aplana.
- Con más árboles, LightGBM llega a 0,98 en entrenamiento y baja a 0,56 en validación: memoriza.
- Parecerse mucho a un cliente moroso no aumenta de forma detectable la probabilidad de caer en mora.
- Crear morosos sintéticos (SMOTENC) baja el ROC-AUC entre 0,02 y 0,04: añade filas, no información.
- Variables derivadas, splines, WoE, interacciones y PCA: ningún cambio supera +0,004 en ROC-AUC. Contar cinco alertas simples ordena igual que la logística (0,618 frente a 0,614).
- Bagging, pasting, subespacios, random patches, redes pequeñas y selección de variables: ninguno supera de forma concluyente a la logística. El mejor gana 0,005 (IC −0,003 a +0,014).
- Los residuales mostraron un error en clientes con 1 a 12 meses de historial. Corregirlo mejoró el ajuste, pero no el desempeño de forma concluyente.

En un caso real, para mejorar harían falta otras variables, como comportamiento de pago o centrales de riesgo. Es evidencia de un techo con estas variables, no una demostración. Algunas cifras vienen de experimentos más detallados que no están en el notebook.

## Equidad

El modelo no usa género, estado civil, edad ni personas a cargo. Aun así quedan diferencias. En la prueba, entre quienes **sí pagan**, señala como alto riesgo:

- a los hombres 6,4 puntos más que a las mujeres (IC 1,0 a 12,2);
- al estado civil "OTROS" 14,5 puntos más que al resto (IC 4,6 a 24,3);
- a los de 18 a 25 años 3,9 puntos más que a los mayores (IC −4,4 a 14,0, no concluyente).

## Limitaciones

- Los datos son sintéticos: el techo y las brechas describen estos datos y pueden depender de cómo se generaron.
- La prueba no es completamente virgen: esos meses se usaron en una versión anterior del proyecto.
- Solo hay 90 morosos en la prueba, por lo que los intervalos son anchos.
- Las probabilidades salen demasiado extremas (pendiente de calibración de 0,63). El score sirve para ordenar, no como probabilidad exacta.
- En la práctica la mora tarda meses en conocerse; con 2 meses de espera, una versión previa del modelo bajó de 0,60 a 0,58 de ROC-AUC.

## Notebooks

**Empieza por `notebooks/mora60_analisis_completo.ipynb`.** Reúne todo el análisis en un solo archivo, con código autocontenido.

Para reproducirlo: instala `requirements-analisis.txt`, coloca `ProductoNuevo.xlsx` en `data/` y ejecútalo.

`eda_riesgo` y `modelo_clasificacion_riesgo_refactorizado` son la versión anterior.

## API (versión anterior del modelo)

> **Aviso.** La API todavía sirve el modelo anterior, no el de este análisis. Ese modelo usa género y estado civil, sus quintiles mezclan entrenamiento y prueba, y propone negar el crédito a Q5. Las conclusiones de arriba **desaconsejan ese uso**; se conserva como ejercicio de despliegue.

El pipeline usa los 17 predictores originales del notebook. Fue congelado como `LogisticRegression | Arboles` con los parámetros de la búsqueda Optuna. El modelo se ajusta en los meses de train; los meses recientes quedan para una sola evaluación fuera de tiempo. El umbral de alerta de 0,11 viene de OOF de train.

### Preparación

1. Coloca `ProductoNuevo.xlsx` en `data/` (o define `DATA_PATH` con su ruta).
2. Crea un entorno virtual e instala `pip install -r requirements.txt`.
3. Ejecuta `python train.py`. Esto genera `artifacts/model.joblib` y `artifacts/metadata.json`. No uses el artefacto sintético de una prueba.
4. Ejecuta `uvicorn main:app --reload` y abre `/docs`. Prueba `GET /health`, `GET /metadata` y `POST /predict`.
5. Para construir la imagen: `docker build -t mora60-api .`. El Dockerfile espera que `artifacts/` ya exista. Luego `docker run --rm -p 8080:8080 mora60-api`.

La entrada `POST /predict` es `{"instances": [{...17 variables originales...}]}`. Consulta los nombres exactos en `/metadata`. La respuesta incluye `score_mora60`, `probabilidad_mora60`, `quintil`, `decision_propuesta`, tasa histórica del quintil y una alerta de umbral separada. La decisión Q1/Q2 = Aprobar; Q3 = Aprobar con condiciones; Q4 = Revisar; Q5 = Negar.

Los cortes aproximados de la imagen son 0,074455, 0,096707, 0,123739 y 0,160517. Se usa el punto medio entre los extremos observados (redondeados a seis decimales). Los quintiles de la imagen se calcularon mezclando scores in-sample de train y scores del test temporal. Son una política ilustrativa y requieren validación fuera de muestra antes de adoptar decisiones automáticas. La salida `predict_proba` no se calibró; se debe interpretar como score de riesgo. Si se vuelve a entrenar con todos los datos, estos cortes dejan de corresponder al modelo sin recalcularlos.
