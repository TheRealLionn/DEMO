"""
ETAPE 4a : vérifier que vos clés API fonctionnent ET lister les modèles réellement
disponibles (les noms changent souvent, on ne devine pas).
"""
import os
import requests
from dotenv import load_dotenv

load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")


def lister_groq():
    print("\n=== GROQ ===")
    if not GROQ_KEY:
        print("Clé GROQ_API_KEY absente du fichier .env"); return
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {GROQ_KEY}"}, timeout=30)
    if r.status_code != 200:
        print("Erreur", r.status_code, r.text[:300]); return
    for m in sorted(x["id"] for x in r.json()["data"]):
        print(" -", m)


def lister_gemini():
    print("\n=== GEMINI ===")
    if not GEMINI_KEY:
        print("Clé GEMINI_API_KEY absente du fichier .env"); return
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
                     headers={"x-goog-api-key": GEMINI_KEY}, timeout=30)
    if r.status_code != 200:
        print("Erreur", r.status_code, r.text[:300]); return
    for m in r.json().get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print(" -", m["name"].replace("models/", ""))


if __name__ == "__main__":
    lister_groq()
    lister_gemini()
    print("\nSi vous voyez des listes de modèles ci-dessus, vos clés fonctionnent.")
