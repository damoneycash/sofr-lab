# SOFR Lab

Prévision du SOFR, le taux au jour le jour en dollars que la Fed de New York publie chaque matin ouvré vers 8h00 (heure de New York). Le projet réunit les données publiques de la Fed et du Trésor, compare de nombreuses méthodes avec le même protocole, puis fait tourner les méthodes retenues sur un site qui se met à jour seul.

Les résultats et la sélection sont dans `notebooks/90_bilan.ipynb`.

## Lancer le site

**Windows :** double-cliquer sur `lancer.bat`. La première fois, il installe ce qu'il faut (plusieurs minutes), puis ouvre le navigateur. Il faut Python 3.11 ou plus récent, avec l'option « Add python.exe to PATH ».

**macOS, Linux :**

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m web.launch
```

## Arborescence

| Dossier | Contenu |
|---|---|
| `sofr_lab/` | Clients des API, calendrier, construction des variables, protocole d'évaluation |
| `sofr_lab/methods/` | Une méthode de prévision par famille, un fichier chacune |
| `notebooks/` | Les données, une étude par famille de méthodes, puis le bilan |
| `results/` | Prévisions rejouées et mesures de chaque méthode, sélection finale |
| `web/` | Le site : serveur, pages, journal des prévisions |
| `data/raw/` | Instantané figé des API, utilisé par les notebooks |
| `tests/` | Absence de fuite du futur, fonctionnement du site |

## Relancer les notebooks

Avec l'environnement activé (`.venv\Scripts\activate` sous Windows) :

```bash
jupyter lab notebooks
```

ou, pour tout réexécuter d'un notebook sans l'ouvrir :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/11_lineaire.ipynb
```

Le notebook `23` (Transformer) demande en plus `pip install torch`. Le site s'en passe.

Ils lisent `data/raw`, pas les API : les résultats restent reproductibles. Pour ajouter une méthode, suivre `GUIDE_METHODES.md`.

## Mettre en ligne gratuitement, sans perdre les données

Le robot `.github/workflows/site.yml` interroge les API plusieurs fois par jour ouvré, enregistre chaque prévision dans le dossier `state/` du dépôt, puis publie le site sur GitHub Pages. L'historique Git garde toutes les versions.

1. Publier ce dossier sur GitHub, en dépôt **public**, branche `main`.
2. Sur GitHub : **Settings > Pages > Source : GitHub Actions**.
3. Facultatif : **Settings > Secrets and variables > Actions**, secret `FRED_API_KEY`.
4. **Actions > Update site > Run workflow**.

Adresse : `https://<compte>.github.io/<dépôt>/`. L'atelier (Sandbox) s'entraîne dans le navigateur du visiteur (`web/static/train.js`), avec les mêmes calculs que `web/workshop.py`. Avant de modifier le projet sur son PC, faire « Pull » pour récupérer les données ajoutées par le robot.

### Avec un serveur

```bash
docker build -t sofr-lab .
docker run -d --restart unless-stopped -p 8000:8000 -v sofr-data:/data sofr-lab
```

Il faut un volume persistant sur `/data` et un hébergement qui ne met pas le site en veille, sinon le journal des prévisions est perdu ou troué. Détails et variables d'environnement : `web/README.md`.

## Tests

```bash
python -m pytest
```

Les prévisions sont des estimations statistiques, ni un taux officiel ni un conseil.
