
from flask import Flask, request, jsonify
import numpy as np
import joblib
import json
import logging
from logging import StreamHandler
from pathlib import Path
from werkzeug.exceptions import HTTPException

# --- Configuración básica de logging (stdout) ---
logger = logging.getLogger("api")
logger.setLevel(logging.INFO)
handler = StreamHandler()
formatter = logging.Formatter(
    fmt='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}'
)
handler.setFormatter(formatter)
logger.addHandler(handler)

# --- Cargar artefacto del modelo al iniciar la app ---
ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "modelo.pkl"
artefacto = joblib.load(ARTIFACT_PATH)
MODEL = artefacto["model"]
FEATURE_NAMES = artefacto["feature_names"]
TARGET_NAMES = artefacto["target_names"]
N_FEATURES = artefacto["n_features"]

# --- Crear la aplicación Flask ---
app = Flask(__name__)

# ----------- Utilidades de validación -----------

def _to_2d_array(features):
    """
    Convierte 'features' en un arreglo 2D (n_samples x n_features).
    - Si viene una lista de una sola fila -> [f1, f2, ..., fn] -> (1, n_features)
    - Si viene una matriz -> [[...],[...],...]                   -> (m, n_features)
    """
    arr = np.array(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != N_FEATURES:
        raise ValueError(f"Se esperaban {N_FEATURES} características por instancia, "
                         f"pero se recibió {arr.shape[1]}.")
    return arr

def _parse_json_predict(payload):
    """
    Soporta dos formatos:
    - {"features":[...]} -> una instancia
    - {"instances":[[...],[...]]} -> varias instancias
    """
    if not isinstance(payload, dict):
        raise ValueError("JSON inválido: se esperaba un objeto.")

    if "features" in payload:
        return _to_2d_array(payload["features"])
    if "instances" in payload:
        return _to_2d_array(payload["instances"])

    raise ValueError("JSON sin claves esperadas: usa 'features' o 'instances'.")

def _parse_csv_predict(body_text):
    """
    Soporte text/csv (estilo SageMaker): filas separadas por salto de línea,
    columnas separadas por coma.
    """
    rows = [r.strip() for r in body_text.strip().splitlines() if r.strip()]
    matrix = []
    for r in rows:
        cols = [float(x) for x in r.split(",")]
        matrix.append(cols)
    return _to_2d_array(matrix)

# ----------- Endpoints -----------

@app.route("/", methods=["GET"])
def raiz():
    """Estado del servicio + metadatos (útil para consumidores)."""
    logger.info("GET /")
    return jsonify({
        "message": "API Breast Cancer lista ✅",
        "model": "RandomForest (sklearn)",
        "expected_n_features": N_FEATURES,
        "feature_names": FEATURE_NAMES,
        "target_names": TARGET_NAMES
    }), 200

@app.route("/predict", methods=["POST"])
def predict():
    """Predicción JSON (formato genérico y sencillo)."""
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Se esperaba JSON en el cuerpo."}), 400

        X = _parse_json_predict(payload)
        preds = MODEL.predict(X).tolist()
        labels = [TARGET_NAMES[p] for p in preds]

        logger.info(f"/predict OK - {len(labels)} instancias")
        return jsonify({"predictions": labels}), 200

    except ValueError as ve:
        logger.info(f"/predict BAD_REQUEST - {ve}")
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("/predict ERROR")
        return jsonify({"error": "Error interno del servidor."}), 500

# --- Endpoints estilo SageMaker (health + invocations) ---

@app.route("/ping", methods=["GET"])
def ping():
    """Healthcheck simple (SageMaker espera 200 si el contenedor está sano)."""
    return "ok", 200

@app.route("/invocations", methods=["POST"])
def invocations():
    """
    SageMaker típico:
    - Content-Type: text/csv -> datos CSV en el cuerpo.
    - Content-Type: application/json -> similar a /predict.
    Devuelve un JSON con 'predictions'.
    """
    try:
        ctype = request.headers.get("Content-Type", "")
        if "text/csv" in ctype:
            body_txt = request.get_data(as_text=True)
            X = _parse_csv_predict(body_txt)
        else:
            payload = request.get_json(silent=True)
            if payload is None:
                return jsonify({"error": "Se esperaba CSV o JSON."}), 400
            X = _parse_json_predict(payload)

        preds = MODEL.predict(X).tolist()
        labels = [TARGET_NAMES[p] for p in preds]
        return jsonify({"predictions": labels}), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception:
        logger.exception("/invocations ERROR")
        return jsonify({"error": "Error interno del servidor."}), 500

# --- Manejador global de excepciones (JSON uniforme) ---
@app.errorhandler(Exception)
def on_error(e):
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code
    logger.exception("UNHANDLED ERROR")
    return jsonify({"error": "Error inesperado."}), 500

# --- Arranque local en VS Code ---
if __name__ == "__main__":
    # 0.0.0.0 para que Docker exponga el puerto hacia fuera
    app.run(host="0.0.0.0", port=5000, debug=True)
# ===========================================================================
