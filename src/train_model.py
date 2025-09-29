
# --- Importaciones estándar ---
import joblib                   # Para serializar (guardar/cargar) artefactos de ML
from pathlib import Path        # Manejo de rutas de forma robusta

# --- ML (scikit-learn) ---
from sklearn.datasets import load_breast_cancer  # Dataset Breast Cancer (UCI)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# --- Configuración de salida ---
ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "modelo.pkl"  # ../modelo.pkl

def main():
    # 1) Cargar dataset Breast Cancer (mismo origen UCI del enlace Kaggle).  :contentReference[oaicite:2]{index=2}
    data = load_breast_cancer()
    X = data.data                            # Matriz de características (n_samples x n_features)
    y = data.target                          # Etiquetas (0=maligno, 1=benigno)
    feature_names = data.feature_names.tolist()  # Nombres de features (para documentar API)
    target_names = ["maligno", "benigno"]        # Etiquetas legibles

    # 2) Split train/test para validación rápida del entrenamiento.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # 3) Pipeline del modelo (fácil de versionar y extender).
    #    RandomForest funciona bien sin muchas suposiciones.
    pipe = Pipeline(steps=[
        ("clf", RandomForestClassifier(
            n_estimators=300,        # Varios árboles para estabilidad
            max_depth=None,          # Profundidad automática
            n_jobs=-1,               # Todos los núcleos
            random_state=42          # Reproducible
        ))
    ])

    # 4) Entrenar el pipeline.
    pipe.fit(X_train, y_train)

    # 5) Métrica simple de sanity-check (accuracy).
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[train_model] Accuracy test: {acc:.3f}")

    # 6) Empaquetar todo lo necesario dentro del artefacto.
    artefacto = {
        "model": pipe,                 # El pipeline ya incluye el clasificador
        "feature_names": feature_names,
        "target_names": target_names,
        "n_features": X.shape[1]
    }

    # 7) Guardar en ../modelo.pkl
    joblib.dump(artefacto, ARTIFACT_PATH)
    print(f"[train_model] Modelo guardado en: {ARTIFACT_PATH}")

if __name__ == "__main__":
    main()
# ===========================================================================
