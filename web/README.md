# Site SOFR Lab

Le site interroge lui-même les API de la Fed et du Trésor, recalcule les prévisions et tient le journal. Une fois en ligne, il n'y a rien à lancer à la main.

## Lancer en local sous Windows

Double-cliquer sur `lancer.bat`, à la racine. Il crée l'environnement `.venv`, installe `requirements.txt`, choisit un port libre à partir de 8000 et ouvre le navigateur. Les fois suivantes, il ne réinstalle que si `requirements.txt` a changé.

À la main, dans PowerShell :

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m web.launch
```

L'instantané de `data/raw` s'affiche d'abord, puis les API prennent le relais. Le site écrit seulement dans `data/web` : `data/raw` reste figé pour les notebooks. Le journal s'arrête quand la fenêtre est fermée : pour un suivi sans trou, il faut le mettre en ligne.

## Déployer

```bash
docker build -t sofr-lab .
docker run -d --name sofr-lab --restart unless-stopped -p 8000:8000 -v sofr-data:/data -e FRED_API_KEY=... sofr-lab
```

Trois conditions chez un hébergeur :

1. **Un volume persistant monté sur `/data`.** Il contient le journal. Sans lui, chaque redéploiement efface le suivi réel. Le volume doit être inscriptible par l'utilisateur 10001.
2. **Un service qui ne s'endort pas.** Les offres gratuites qui coupent le site sans visiteur font rater des prévisions. Elles apparaissent alors « Non émise » : le site ne les reconstitue jamais après coup.
3. **Une seule instance, un seul processus.** Le fil d'actualisation vit dans le serveur web.

Mémoire : environ 300 Mo pour le site, autant en plus pendant un calcul de l'atelier. Prévoir 1 Go. Un passage du matin dure 10 à 20 s de calcul avec une dizaine de méthodes, hors temps de réponse des API. Le port suit la variable `PORT`. Contrôle de santé : `/api/health`.

Mettre le site derrière le HTTPS de l'hébergeur. Il n'a ni compte ni donnée personnelle.

## Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `FRED_API_KEY` | vide | Clé gratuite FRED, conseillée en production |
| `SOFR_LAB_STATE` | `data/web` (`/data` dans Docker) | Dernier état, panel, journal, cache |
| `SOFR_LAB_JOURNAL` | `<STATE>/journal.sqlite3` | Fichier du journal |
| `SOFR_LAB_RAW` | `<STATE>/raw` | Cache des API |
| `SOFR_LAB_SEED` | `data/raw` | Instantané copié au premier démarrage |
| `SOFR_LAB_AUTO_REFRESH` | `1` | `0` : consultation seule |
| `SOFR_LAB_MAX_LIVE` | `8` | Méthodes en direct sans `selection.json` |
| `SOFR_LAB_TRAIN_TIMEOUT` | `60` | Limite de l'atelier, en secondes |
| `LOG_LEVEL` | `INFO` | Détail des journaux |

## Ce que fait le site tout seul (heure de New York)

| Moment | Action |
|---|---|
| Vers 8h00 | Nouveau fixing : vérification des prévisions en attente, réentraînement, prévision préliminaire du jour |
| Vers 13h15 | Résultats ON RRP : nouveau calcul |
| Vers 13h45 | Dernière opération repo de la Fed : prévision définitive |
| Le reste du temps | Toutes les heures en journée ouvrée, toutes les 3 heures sinon |

Toutes les sources sont interrogées le matin puis au plus toutes les 3 heures. Entre-temps, seulement celle dont on attend un résultat et celles qui étaient en panne.

Si une donnée attendue tarde, le site réessaie toutes les 5 minutes. Si une API est en panne, il garde la dernière valeur, l'affiche et réessaie au plus tard après 15 minutes.

## Données incomplètes

La page d'accueil le dit, et aucun signal n'est donné, dans les cas ci-dessous. Dans les deux premiers, elle affiche en plus la référence `policy_anchor` à la place de la championne, sans probabilités ni explications : les autres méthodes utilisent les règlements du Trésor et se tromperaient.


- aucune annonce d'émission du Trésor n'est arrivée depuis plus de 3 jours ouvrés. Fiscal Data publie avec plusieurs semaines de retard ; seul TreasuryDirect couvre la période récente. Sans lui, les règlements compteraient pour zéro ;
- il y a un trou entre ces deux sources. TreasuryDirect ne remonte qu'à 120 jours : si Fiscal Data prenait plus de retard que cela, un démarrage sans historique aurait ce trou ;
- les opérations de la Fed, FRED ou le compte du Trésor sont trop anciens.

## Démarrer sans instantané

Le dossier `data/raw` n'est pas indispensable : si le cache est vide, le site télécharge tout l'historique. La première prévision attend alors la fin de ce téléchargement, et les cinq sources principales doivent toutes répondre au moins une fois.

## Journal

`journal.sqlite3` enregistre la première prévision préliminaire et la première définitive de chaque fixing, pour chaque méthode calculée en direct. La base refuse les prévisions tardives, les modifications et les suppressions. Export : `/api/journal.csv`. Pour une sauvegarde à chaud : `sqlite3 journal.sqlite3 ".backup copie.sqlite3"`.

Il garde aussi les probabilités de hausse, de stabilité et de baisse quand la méthode les donne, et le seuil du signal en vigueur à ce moment-là. Une base créée par une version plus ancienne est complétée au démarrage, sans toucher aux lignes existantes.

## Ajouter une méthode

Déposer `sofr_lab/methods/<nom>.py` et les fichiers `results/<nom>.csv` et `.json`, puis redéployer. Le site la trouve par le registre. Avec `results/selection.json`, seules les méthodes de `retained` et les références tournent en production, et `champion` est affichée à l'accueil. Si elle échoue, la suivante prend sa place et la page le dit.

Le site utilise aussi, sans réglage, ce que la méthode sait faire de plus :

| La méthode offre | Le site affiche |
|---|---|
| `p_down`, `p_stable`, `p_up` dans `predict` | Le sens du prochain fixing |
| `distribution(X, history)` | La loi au point de base, sur la règle graduée |
| `explain(d)` | La décomposition en pb |
| `analogues(X, history, n)` | Les jours passés semblables |

Le signal « fort » demande une clé `signal` dans `selection.json` : `{"method", "threshold", "hit_rate_test", "coverage_test", "n_test", "hits_test"}`. Sans elle, aucun signal.

## Français et anglais

Le visiteur choisit la langue en haut de page. Son choix est gardé dans son navigateur ; à la première visite, le site s'ouvre en anglais.

- `web/static/i18n/fr.json` et `en.json` : tous les textes du site, avec les mêmes clés.
- `web/static/i18n/content.en.json` : traductions des noms, descriptions, notes et avis écrits en français dans `sofr_lab/methods/` et `results/`. Chaque traduction garde la phrase d'origine (`fr`). Si l'original change, le site affiche le français, signalé « in French », jusqu'à la mise à jour.
- Le bilan peut aussi écrire `summary_en` et, dans `ranking`, `verdict_en` dans `selection.json` : ils passent en premier.
- Le serveur n'envoie que des codes, jamais de phrases.

Les tests échouent si une clé manque dans une langue ou si une méthode n'a pas de traduction à jour.

## Tests

`python -m pytest tests/test_web.py`. Les API y sont simulées depuis `data/raw`, sans réseau.
