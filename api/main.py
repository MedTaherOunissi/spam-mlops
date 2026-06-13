from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("../model/spam_model.pkl")

@app.get("/")
def home():
    return {"message": "Spam Detection API"}

@app.post("/predict")
def predict(data: dict):
    text = data["text"]

    prediction = model.predict([text])[0]

    return {
        "text": text,
        "prediction": prediction
    }
