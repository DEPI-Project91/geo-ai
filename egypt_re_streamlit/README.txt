1) pip install -r requirements.txt
2) streamlit run app.py      -> http://localhost:8501

model_outputs/ already holds the model results (cross-validation, test scores, importance, predictions).
To regenerate them from the data (about 5 minutes; the app model is set by APP_MODEL in train_models.py):  python train_models.py
