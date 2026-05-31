from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import os
from dotenv import load_dotenv
from groq import Groq

import joblib
import numpy as np

# Charger les variables d'environnement
load_dotenv()

# Application
app = FastAPI(
    title="SenSante API",
    description="Assistant pré-diagnostic médical",
    version="0.2.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
def root():
    return {"status": "ok", "message": "SenSante API is running"}

# Chargement modèle
print("Chargement du modèle...")

from pathlib import Path
BASE_DIR = Path(__file__).parent.parent  # remonte à sensante/

model     = joblib.load(BASE_DIR / "models/model.pkl")
le_sexe   = joblib.load(BASE_DIR / "models/encoder_sexe.pkl")
le_region = joblib.load(BASE_DIR / "models/encoder_region.pkl")

print("Modèle chargé")

# Client Groq (chargé au démarrage)
groq_client = None
groq_api_key = os.getenv("GROQ_API_KEY")
if groq_api_key:
    groq_client = Groq(api_key=groq_api_key)
    print("Client Groq initialisé.")
else:
    print("ATTENTION : GROQ_API_KEY non trouvée. "
          "/explain sera désactivé.")

SYSTEM_PROMPT = """Tu es un assistant médical sénégalais.
Tu reçois un diagnostic et des données patient.
Explique le résultat en français simple,
comme un médecin parlerait à son patient.
Sois rassurant mais recommande toujours
une consultation médicale.
Maximum 3 phrases.
Ne fais JAMAIS de diagnostic toi-même.
Tu expliques uniquement le diagnostic fourni."""

# Schéma de la requête /predict
class PatientData(BaseModel):
    age: int
    sexe: str                # "M" ou "F"
    temperature: float
    tension_sys: int
    toux: bool
    fatigue: bool
    maux_tete: bool
    region: str              # "Dakar", "Thiès", "Saint-Louis"...

# Schémas de la requête /explain
class ExplainInput(BaseModel):
    diagnostic: str = Field(...,
        description="Diagnostic prédit par le modèle")
    probabilite: float = Field(...,
        description="Probabilité du diagnostic")
    age: int
    sexe: str
    temperature: float
    region: str

class ExplainOutput(BaseModel):
    explication: str = Field(...,
        description="Explication en francais")
    modele_llm: str = Field(
        default="llama-3.1-8b-instant",
        description="Modèle LLM utilisé")

@app.post("/predict")
def predict(patient: PatientData):
    # Encodage
    sexe_enc   = le_sexe.transform([patient.sexe])[0]
    region_enc = le_region.transform([patient.region])[0]

    # Vecteur de features (même ordre que l'entraînement)
    features = np.array([[
        patient.age,
        sexe_enc,
        patient.temperature,
        patient.tension_sys,
        int(patient.toux),
        int(patient.fatigue),
        int(patient.maux_tete),
        region_enc
    ]])

    # Prédiction
    diagnostic = model.predict(features)[0]
    probas     = model.predict_proba(features)[0]
    proba_max  = float(probas.max())

    # Probabilités par classe
    probas_detail = {
        classe: round(float(proba), 4)
        for classe, proba in zip(model.classes_, probas)
    }

    return {
        "diagnostic": diagnostic,
        "probabilite": round(proba_max, 4),
        "probabilites": probas_detail
    }

@app.post("/explain", response_model=ExplainOutput)
def explain(data: ExplainInput):
    """Expliquer un diagnostic en français avec un LLM."""
    if not groq_client:
        return ExplainOutput(
            explication="Service d'explication indisponible. "
                        "Clé API non configurée.",
            modele_llm="aucun"
        )

    # Construire le user prompt
    user_prompt = (
        f"Patient : {data.sexe}, {data.age} ans, "
        f"région {data.region}\n"
        f"Température : {data.temperature} C\n"
        f"Diagnostic du modèle : {data.diagnostic} "
        f"(probabilité {data.probabilite:.0%})\n"
        f"Explique ce résultat au patient."
    )

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system",
                 "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": user_prompt}
            ],
            max_tokens=200,
            temperature=0.3
        )
        explication = response.choices[0].message.content
    except Exception as e:
        explication = (
            f"Erreur lors de l'appel au LLM : {str(e)}")

    return ExplainOutput(explication=explication)