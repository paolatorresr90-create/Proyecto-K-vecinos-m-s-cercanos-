Clasificador de Calidad de Vinos con KNN 🍷

Este proyecto aplica el algoritmo de K-Vecinos más Cercanos (K-Nearest Neighbors) para predecir la calidad de un vino tinto basándose en sus características fisicoquímicas. Es un modelo de clasificación multiclase entrenado con el popular dataset "Wine Quality" de la UCI.

📋 Descripción del Proyecto:El objetivo es determinar si un vino pertenece a una categoría de calidad (del 3 al 8) analizando variables como la acidez, el azúcar residual, el pH y el nivel de alcohol.

Retos Técnicos Superados:

-Preprocesamiento de Datos: Se realizó una limpieza profunda de los nombres de las columnas, eliminando comillas dobles y espacios en blanco que impedían la lectura correcta de los datos.
-Manejo de Formatos: Resolución de conflictos de lectura en archivos CSV con separadores de punto y coma (;).
-Escalado de Características: Implementación de StandardScaler para normalizar las variables, ya que KNN es un algoritmo basado en distancias y requiere que todos los datos estén en la misma escala para no sesgar las predicciones.

🛠️ Tecnologías Utilizadas:

Python 3.12
Pandas: Manipulación y limpieza de datos
Scikit-learn: Implementación del modelo KNN, escalado y métricas.
Matplotlib y Seaborn: Visualización de datos (EDA) y matrices de confusión 

📊 Optimización de Hiperparámetros

Para maximizar el rendimiento del modelo, se realizó un análisis del valor de $K$ (n_neighbors) probando un rango de 1 a 20.

Resultado: El mejor rendimiento se obtuvo con $K = 1$, logrando una precisión (accuracy) aproximada del 62%.
Observación: Se detectó que el modelo es muy eficiente clasificando las calidades más frecuentes (5 y 6), pero presenta retos con las clases extremas debido al desbalance del dataset original.

📁 Estrucruta del Repositorio
data/raw/: Contiene el dataset original en formato CSV.
models/: Contiene el modelo entrenado (knn_model.sav) y el escalador (scaler.sav).
src/explore.ipynb: Notebook con todo el proceso de análisis exploratorio (EDA) y entrenamiento.
src/app.py: Script principal para realizar nuevas predicciones.

🚀 Cómo usar
Ejecuta python src/app.py para probar una predicción con datos de ejemplo.