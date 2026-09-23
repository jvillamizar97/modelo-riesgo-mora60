# Modelo de riesgo Mora60

Proyecto de clasificación de riesgo crediticio para identificar clientes con
probabilidad de presentar mora superior a 60 días.

## Objetivo

Construir y desplegar un modelo de clasificación que permita estimar el riesgo
de mora de nuevos clientes utilizando información sociodemográfica y financiera.

## Modelamiento

Se comparan diferentes algoritmos:

- Logistic Regression
- KNN
- XGBoost
- LightGBM
- CatBoost

La evaluación utiliza separación temporal entre entrenamiento y prueba,
validación cruzada temporal, optimización de hiperparámetros con Optuna
y selección del threshold orientada a mejorar el recall de clientes morosos.

## Estructura

```text
modelo-riesgo-mora60/
├── notebooks/
├── src/
├── app/
├── tests/
├── artifacts/
├── data/
├── README.md
├── requirements.txt
└── .gitignore