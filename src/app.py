from utils import db_connect
engine = db_connect()

import pickle
import pandas as pd
import os

# 1. Definir rutas de los archivos guardados
model_path = "models/knn_model.sav"
scaler_path = "models/scaler.sav"

def predict_wine_quality(features):
    """
    Carga el modelo y escalador, y predice la calidad de un vino.
    """
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return "❌ Error: No se encuentran los archivos .sav en /models. Ejecuta el notebook primero."

    # 2. Cargar el modelo y el escalador
    model = pickle.load(open(model_path, "rb"))
    scaler = pickle.load(open(scaler_path, "rb"))

    # 3. Escalar los datos de entrada y predecir
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)[0]
    
    return f"🍷 La calidad estimada de este vino es: {prediction}"

if __name__ == "__main__":
    # Datos de ejemplo de tus instrucciones
    sample_wine = [7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4]
    
    print("--- Probando Sommelier IA ---")
    resultado = predict_wine_quality(sample_wine)
    print(resultado)