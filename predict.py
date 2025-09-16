# src/predict.py
import pandas as pd
import joblib
import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

EPSILON = 1e-6  

class StackingClassifier(BaseEstimator, ClassifierMixin):
    """Stacking classifier with base models and meta-model"""
    def __init__(self, base_models=None, meta_model=None):
        self.base_models = base_models
        self.meta_model = meta_model

    def fit(self, X, y):
        self.base_models_ = [clone(m) for m in self.base_models]
        self.meta_model_ = clone(self.meta_model)

        base_preds = []
        for model in self.base_models_:
            model.fit(X, y)
            base_preds.append(model.predict_proba(X)[:, 1].reshape(-1, 1))

        stacked_features = np.hstack(base_preds)
        self.meta_model_.fit(stacked_features, y)
        return self

    def predict(self, X):
        base_preds = [m.predict_proba(X)[:, 1].reshape(-1, 1) for m in self.base_models_]
        stacked_features = np.hstack(base_preds)
        return self.meta_model_.predict(stacked_features)

    def predict_proba(self, X):
        base_preds = [m.predict_proba(X)[:, 1].reshape(-1, 1) for m in self.base_models_]
        stacked_features = np.hstack(base_preds)
        return self.meta_model_.predict_proba(stacked_features)

def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "../models/hybrid_model_safe.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    return model

def predict_purchase(model, user_data):
    df = pd.DataFrame([user_data])
    categorical_cols = ["SEX_ID", "GENRE_NAME"]
    for col in categorical_cols:
        df[col] = df[col].astype(str)

    prediction = model.predict(df)

    if hasattr(model, "classes_") and hasattr(model, "predict_proba"):
        proba = model.predict_proba(df)
        if 1 in model.classes_:
            class_index = list(model.classes_).index(1)
            probability = proba[:, class_index][0]
        else:
            probability = 0.0
    else:
        probability = float(prediction[0])

    probability = max(EPSILON, min(1 - EPSILON, probability))

    return prediction[0], probability
