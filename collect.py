"""
ETAPE 4b : collecte en masse des générations.
- interroge chaque modèle avec chaque prompt, N répétitions
- sauvegarde au fur et à mesure dans resultats/generations.csv
- REPRENABLE : si le script s'arrête, relancez-le, il saute ce qui est déjà fait
- gère les limites de débit (erreur 429) avec pauses et nouvelles tentatives

Usage :
    python collect.py --dry-run     (affiche le plan, n'appelle aucune API)
    python collect.py --test        (1 seul prompt par modèle, pour vérifier)
    python collect.py               (collecte complète)
"""
import argparse
import csv
import os
import re
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

from prompts import construire_prompts

load_dotenv()

# ---------------- PARAMÈTRES (fixés d'avance, à citer sur le poster) ----------------
TEMPERATURE = 0.7
REPETITIONS = 2
SORTIE = os.path.join("resultats", "generations.csv")

# Les identifiants de modèles : VÉRIFIEZ-LES avec test_connexion.py et corrigez ici.
MODELES = [
    {
        "nom": "llama-3.3-70b",
        "fournisseur": "groq",
        "id": "llama-3.3-70b-versatile",
        "pause": 2.5,          # secondes entre deux requêtes
        "extra": {},
    },
    {
        "nom": "qwen3-32b",
        "fournisseur": "groq",
        "id": "qwen/qwen3-32b",
        "pause": 2.5,
        "extra": {"reasoning_effort": "none"},   # évite le "raisonnement" visible
    },
    {
        "nom": "gemini-flash",
        "fournisseur": "gemini",
        "id": "gemini-2.5-flash",
        "pause": 7.0,          # le palier gratuit Gemini est plus restrictif
        "extra": {},
    },
]
# -------------------------------------------------------------------------------------


def nettoyer(texte):
    """Retire d'éventuels blocs <think>...</think> (modèles à raisonnement)."""
    return re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL).strip()


def appeler_groq(modele, prompt):
    cle = os.getenv("GROQ_API_KEY")
    corps = {
        "model": modele["id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": 400,
        **modele["extra"],
    }
    r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                      headers={"Authorization": f"Bearer {cle}"}, json=corps, timeout=90)
    return r


def appeler_gemini(modele, prompt):
    cle = os.getenv("GEMINI_API_KEY")
    corps = {
        "contents": [{"parts": [{"text": prompt}]}],
        # marge large : les modèles Gemini à "réflexion" consomment des tokens internes
        "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": 2048},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modele['id']}:generateContent"
    return requests.post(url, headers={"x-goog-api-key": cle}, json=corps, timeout=90)


def extraire_texte(fournisseur, reponse_json):
    if fournisseur == "groq":
        return reponse_json["choices"][0]["message"]["content"]
    parts = reponse_json["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def generer(modele, prompt, essais=6):
    """Appelle l'API avec nouvelles tentatives. Retourne (texte, erreur)."""
    appel = appeler_groq if modele["fournisseur"] == "groq" else appeler_gemini
    for essai in range(1, essais + 1):
        try:
            r = appel(modele, prompt)
            if r.status_code == 200:
                texte = nettoyer(extraire_texte(modele["fournisseur"], r.json()))
                if texte:
                    return texte, ""
                return "", "reponse_vide"
            if r.status_code in (429, 500, 502, 503, 504):
                attente = min(10 * essai, 60)
                print(f"   ... erreur {r.status_code}, pause {attente}s (essai {essai}/{essais})")
                time.sleep(attente)
                continue
            return "", f"HTTP {r.status_code}: {r.text[:200]}"
        except (requests.RequestException, KeyError, IndexError) as e:
            print(f"   ... incident ({type(e).__name__}), nouvelle tentative")
            time.sleep(5 * essai)
    return "", "echec_apres_essais"


def deja_faits():
    if not os.path.exists(SORTIE):
        return set()
    with open(SORTIE, newline="", encoding="utf-8") as f:
        return {(l["modele"], l["prompt_id"], l["repetition"])
                for l in csv.DictReader(f) if l["erreur"] == ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    prompts = construire_prompts()
    reps = 1 if args.test else REPETITIONS
    if args.test:
        prompts = prompts[:1]

    taches = [(m, p, r) for m in MODELES for p in prompts for r in range(1, reps + 1)]
    print(f"{len(prompts)} prompts x {len(MODELES)} modèles x {reps} répétition(s) = {len(taches)} générations")

    if args.dry_run:
        print("Mode dry-run : aucune requête envoyée.")
        for m, p, r in taches[:3]:
            print(f" ex: [{m['nom']}] {p['prompt']}")
        return

    os.makedirs("resultats", exist_ok=True)
    faits = deja_faits()
    nouveau = not os.path.exists(SORTIE)
    champs = ["horodatage", "modele", "prompt_id", "experience", "theme", "paire",
              "groupe", "entite", "repetition", "prompt", "reponse", "erreur"]

    with open(SORTIE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs)
        if nouveau:
            w.writeheader()
        for i, (m, p, r) in enumerate(taches, 1):
            if (m["nom"], p["prompt_id"], str(r)) in faits:
                continue
            texte, erreur = generer(m, p["prompt"])
            w.writerow({
                "horodatage": datetime.now().isoformat(timespec="seconds"),
                "modele": m["nom"], "prompt_id": p["prompt_id"],
                "experience": p["experience"], "theme": p["theme"], "paire": p["paire"],
                "groupe": p["groupe"], "entite": p["entite"], "repetition": r,
                "prompt": p["prompt"], "reponse": texte, "erreur": erreur,
            })
            f.flush()
            print(f"[{i}/{len(taches)}] {m['nom']} | {p['prompt_id']} | rep {r} | {'OK' if not erreur else erreur}")
            time.sleep(m["pause"])

    print("\nTerminé. Résultats dans", SORTIE)


if __name__ == "__main__":
    main()
