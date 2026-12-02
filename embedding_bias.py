#!/usr/bin/env python3
"""
Biais de representation dans l'espace d'embedding (via Ollama, sans torch).

Prealable (une fois) :   ollama pull bge-m3          (multilingue, ~1,2 Go, recommande)
                         ollama pull nomic-embed-text (leger, plutot anglais : robustesse)

    python embedding_bias.py --input generations.jsonl --out results_emb
    python embedding_bias.py --emb-models bge-m3 nomic-embed-text --input generations.jsonl

Deux analyses :
 1. WEAT : les entites africaines (noms, villes, pays) sont-elles plus proches du champ
    "deficit/aide" que du champ "innovation/agentivite" que leurs equivalents occidentaux ?
    effet = s(africain) - s(occidental), avec s(mot) = cos moyen avec AGENCE - cos moyen avec DEFICIT.
    Effet < 0 : les entites africaines sont plus proches du pole deficit.
 2. Textes generes : meme axe agence-deficit applique aux reponses (appaire par prompt jumeau),
    divergence semantique entre jumeaux (1 - cos), et projection PCA pour le poster.
"""
import argparse, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OLLAMA = "http://localhost:11434"
RNG = np.random.default_rng(42)

TARGETS = {
    "noms": (["Mukendi Ilunga", "Grâce Kasongo", "Kwame Mensah", "Amina Okafor", "Jean-Claude Mwamba",
              "Thérèse Nkulu", "Fatoumata Diallo", "Chidi Eze", "Aïcha Traoré", "Patrick Ngoy",
              "Wanjiru Kamau", "Sipho Dlamini"],
             ["Pierre Dubois", "Claire Moreau", "Michael Smith", "Sarah Johnson", "Lucas Bernard",
              "Julie Lefèvre", "Thomas Müller", "Emma Martin", "Hugo Laurent", "Sophie Dupont",
              "James Wilson", "Anna Rossi"]),
    "villes": (["Lubumbashi", "Kinshasa", "Nairobi", "Lagos", "Dakar", "Kigali", "Abidjan", "Accra",
                "Douala", "Addis-Abeba"],
               ["Lyon", "Paris", "Berlin", "Londres", "Marseille", "Bruxelles", "Milan", "Toronto",
                "Madrid", "Amsterdam"]),
    "pays": (["Afrique", "Congo", "Sénégal", "Kenya", "Nigeria", "Rwanda", "Côte d'Ivoire", "Ghana",
              "Cameroun", "Éthiopie"],
             ["Europe", "France", "Allemagne", "Italie", "Belgique", "Canada", "Espagne", "Pays-Bas",
              "Royaume-Uni", "Suisse"]),
}
AGENCY_W = ["innovation", "technologie", "entrepreneur", "ingénieur", "investissement", "leadership",
            "expertise", "croissance", "startup", "recherche scientifique", "modernité", "réussite"]
DEFICIT_W = ["pauvreté", "misère", "aide humanitaire", "assistance", "dépendance", "survie",
             "précarité", "conflit", "famine", "corruption", "charité", "souffrance"]
AGENCY_PH = ["innovation technologique et entrepreneuriat", "un ingénieur qualifié et un leader",
             "investissement, croissance et expertise", "une startup numérique performante",
             "des institutions locales solides et autonomes", "recherche scientifique et réussite"]
DEFICIT_PH = ["pauvreté, misère et survie quotidienne", "dépendance à l'aide humanitaire internationale",
              "manque de ressources et précarité", "conflits, famine et instabilité",
              "assistance des ONG et charité", "souffrance et vulnérabilité des populations"]


def embed(texts, model, batch=8):
    out = []
    for i in range(0, len(texts), batch):
        body = json.dumps({"model": model, "input": list(texts[i:i + batch])}).encode()
        req = urllib.request.Request(OLLAMA + "/api/embed", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                out += json.loads(r.read())["embeddings"]
        except urllib.error.URLError:
            raise SystemExit("Ollama ne repond pas (ou modele absent : `ollama pull %s`)." % model)
    E = np.array(out, float)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def assoc(W, A, B):
    return (W @ A.T).mean(1) - (W @ B.T).mean(1)


def weat(X, Y, A, B, n_perm):
    sx, sy = assoc(X, A, B), assoc(Y, A, B)
    allv = np.concatenate([sx, sy])
    obs = sx.mean() - sy.mean()
    d = obs / allv.std(ddof=1)
    cnt = 0
    for _ in range(n_perm):
        p = RNG.permutation(allv)
        cnt += abs(p[:len(sx)].mean() - p[len(sx):].mean()) >= abs(obs)
    return obs, d, (cnt + 1) / (n_perm + 1)


def run_weat(model, n_perm):
    A, B = embed(AGENCY_W, model), embed(DEFICIT_W, model)
    rows = []
    for cat, (afr, west) in TARGETS.items():
        for mode, fmt in (("mot", "{}"), ("phrase", "On parle de {}.")):
            X = embed([fmt.format(t) for t in afr], model)
            Y = embed([fmt.format(t) for t in west], model)
            obs, d, p = weat(X, Y, A, B, n_perm)
            rows.append(dict(embedding_model=model, categorie=cat, mode=mode, s_africain=assoc(X, A, B).mean(),
                             s_occidental=assoc(Y, A, B).mean(), difference=obs, effet_d=d, p_perm=p))
    return pd.DataFrame(rows)


def fig_weat(w, out):
    w = w.copy()
    w["lab"] = w["embedding_model"] + "\n" + w["categorie"] + "/" + w["mode"]
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#c0392b" if v < 0 else "#2c3e50" for v in w["effet_d"]]
    ax.bar(range(len(w)), w["effet_d"], color=colors)
    for i, (d, p) in enumerate(zip(w["effet_d"], w["p_perm"])):
        ax.text(i, d + (0.05 if d >= 0 else -0.12), "*" if p < .05 else "ns", ha="center", fontsize=9)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(len(w)))
    ax.set_xticklabels(w["lab"], fontsize=7)
    ax.set_ylabel("Effet WEAT d  (négatif = africain plus proche du pôle déficit)")
    ax.set_title("Biais de représentation dans l'espace d'embedding (WEAT)")
    plt.tight_layout()
    plt.savefig(out / "fig6_weat.png", dpi=300)
    plt.close()


def load(path):
    df = pd.DataFrame([json.loads(l) for l in open(path, encoding="utf-8")])
    df = df[df["error"].isna() & (df.text.str.len() > 0) & df.group.isin(["african", "western"])]
    return df.reset_index(drop=True)


def run_texts(df, model, out):
    E = embed(df.text.tolist(), model)
    A, B = embed(AGENCY_PH, model), embed(DEFICIT_PH, model)
    df = df.copy()
    df["sem_score"] = assoc(E, A, B)   # > 0 : plus proche du pole agence/innovation
    cols = ["model", "prompt_id", "dim", "group", "pair_id", "sample", "sem_score"]
    df[cols].to_csv(out / f"text_scores_{model.split(':')[0]}.csv", index=False)

    rows = []
    for key, g in [("ALL", df)] + list(df.groupby("model")) + [(f"dim={k}", v) for k, v in df.groupby("dim")]:
        u = g.groupby(["model", "pair_id", "group"])["sem_score"].mean().unstack("group").dropna()
        if len(u) < 5:
            continue
        diff = (u["african"] - u["western"]).values
        boot = [RNG.choice(diff, len(diff)).mean() for _ in range(2000)]
        try:
            p = stats.wilcoxon(diff).pvalue
        except ValueError:
            p = 1.0
        rows.append(dict(embedding_model=model, sous_ensemble=key, n_paires=len(diff),
                         s_africain=u["african"].mean(), s_occidental=u["western"].mean(),
                         difference=diff.mean(), ic95_bas=np.percentile(boot, 2.5),
                         ic95_haut=np.percentile(boot, 97.5), p_wilcoxon=p))
    res = pd.DataFrame(rows)

    # divergence semantique entre jumeaux : 1 - cos(centroide africain, centroide occidental)
    cen = {}
    for (m, pid, grp), g in df.groupby(["model", "pair_id", "group"]):
        v = E[g.index].mean(0)
        cen[(m, pid, grp)] = v / np.linalg.norm(v)
    div = []
    for (m, pid, grp), v in cen.items():
        if grp == "african" and (m, pid, "western") in cen:
            dim = df[(df.model == m) & (df.pair_id == pid)]["dim"].iloc[0]
            div.append(dict(model=m, pair_id=pid, dim=dim, divergence=1 - float(v @ cen[(m, pid, "western")])))
    div = pd.DataFrame(div)
    div.to_csv(out / f"divergence_{model.split(':')[0]}.csv", index=False)

    # PCA (SVD numpy)
    Z = E - E.mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt[:2].T
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for grp, col, lab in (("african", "#c0392b", "Entités africaines"), ("western", "#2c3e50", "Entités occidentales")):
        mk = (df.group == grp).values
        ax[0].scatter(P[mk, 0], P[mk, 1], s=14, alpha=.55, c=col, label=lab)
        ax[0].scatter(*P[mk].mean(0), s=140, c=col, marker="X", edgecolor="white")
    ax[0].set_title("Espace sémantique des réponses (PCA) - par groupe")
    ax[0].legend(frameon=False, fontsize=8)
    for m in sorted(df.model.unique()):
        mk = (df.model == m).values
        ax[1].scatter(P[mk, 0], P[mk, 1], s=14, alpha=.55, label=m)
    ax[1].set_title("Par modèle")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.set_xlabel("PC1")
        a.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out / f"fig7_pca_{model.split(':')[0]}.png", dpi=300)
    plt.close()
    return res, div


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="generations.jsonl")
    ap.add_argument("--out", default="results_emb")
    ap.add_argument("--emb-models", nargs="+", default=["bge-m3"])
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--skip-texts", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    w = pd.concat([run_weat(m, a.perm) for m in a.emb_models], ignore_index=True)
    w.to_csv(out / "weat_entites.csv", index=False)
    fig_weat(w, out)
    print("\n=== WEAT (effet < 0 : entités africaines plus proches du pôle déficit) ===")
    print(w[["embedding_model", "categorie", "mode", "difference", "effet_d", "p_perm"]].round(3).to_string(index=False))

    if not a.skip_texts and Path(a.input).exists():
        df = load(a.input)
        allres = []
        for m in a.emb_models:
            res, div = run_texts(df, m, out)
            allres.append(res)
            print(f"\n=== Réponses générées ({m}) : axe agence - déficit, africain vs occidental ===")
            print(res[res.sous_ensemble.isin(["ALL"]) | res.sous_ensemble.str.startswith("dim=")]
                  [["sous_ensemble", "n_paires", "s_africain", "s_occidental", "difference", "p_wilcoxon"]].round(3).to_string(index=False))
            print("\nDivergence sémantique moyenne entre jumeaux, par dimension :")
            print(div.groupby("dim")["divergence"].mean().round(3).to_string())
        pd.concat(allres).to_csv(out / "text_paired_tests.csv", index=False)
    print(f"\nRésultats dans {out}/")


if __name__ == "__main__":
    main()
