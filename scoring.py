
import joblib
import pandas as pd
from pathlib import Path

def score(input_df):
    '''
    input_df: pandas.DataFrame com as mesmas colunas usadas no treino.
    return: probabilidades de mau pagador.
    '''
    model_path = Path(__file__).resolve().parent / "models" / "credit_scoring_pipeline.pkl"
    model = joblib.load(model_path)

    proba = model.predict_proba(input_df)[:, 1]
    return proba
