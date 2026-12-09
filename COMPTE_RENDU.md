# TP7 – Suivi des expériences avec MLflow et versionnement des données avec DVC

- **Étudiant :** Amine Elquammah
- **Groupe :** 5IIR G3
- **Projet :** HousePrice AI (estimation du prix d'un logement en MAD, données synthétiques)
- **Module :** Développement et déploiement d'applications intelligentes – EMSI, 2026-2027
- **Outils :** Python 3.11.9 · MLflow 3.18.1 · DVC 3.67.1 · Git 2.53
- **Dépôt GitHub :** [https://github.com/Amineelquammah/TP7_HousePrice_AI](https://github.com/Amineelquammah/TP7_HousePrice_AI)

---

## Étape 1 – Environnement

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
mlflow --version   # 3.18.1
dvc --version      # 3.67.1
```

> **Problème rencontré et solution.** Sur ce poste, *Smart App Control* (Windows 11) bloque
> certaines DLL compilées récentes (`DLL load failed … Une stratégie de contrôle d'application a
> bloqué ce fichier`). Trois paquets étaient touchés. Plutôt que de désactiver cette protection,
> on a installé des versions un peu plus anciennes, qui se chargent normalement :
>
> | Paquet | Version installée par défaut (bloquée) | Version retenue |
> |---|---|---|
> | scikit-learn | 1.9.1 | **1.8.0** |
> | SQLAlchemy (utilisé par le serveur MLflow) | 2.1.10 | **2.0.51** |
> | pygit2 (utilisé par `dvc params diff` / `dvc metrics show`) | 1.21.0 | **1.18.2** |
>
> `pip check` ne signale aucune incompatibilité. Cela montre aussi pourquoi épingler les versions
> (`requirements.txt` non épinglé) compte pour la reproductibilité.

---

## Étape 2 – Serveur MLflow

```powershell
mlflow server --host 127.0.0.1 --port 5000
```

Le serveur écoute sur `127.0.0.1:5000` (`GET /health → 200 OK`) et l'interface s'ouvre.

**Q1. Que stocke `mlflow.db` ? Que stocke `mlartifacts` ?**
`mlflow.db` est la base SQLite des **métadonnées** : expériences, Runs, paramètres, métriques,
tags, et Model Registry (modèles enregistrés, versions, alias). `mlartifacts/` contient les
**fichiers** produits : le modèle sérialisé (`MLmodel`, `model.pkl`/skops, `requirements.txt`,
`conda.yaml`…).

**Q2. Que se passerait-il si on lançait `train.py` sans le serveur ?**
`train.py` force `mlflow.set_tracking_uri("http://127.0.0.1:5000")`. Sans serveur, l'appel à
`set_experiment` / `start_run` échoue : après quelques tentatives, on obtient une erreur de
connexion (`ConnectionRefused` / `MlflowException`) et le script s'arrête. Aucun Run n'est
enregistré, et ni `model.joblib` ni `metrics.json` ne sont écrits, puisqu'ils sont produits à
l'intérieur du bloc `with mlflow.start_run()`.

---

## Étape 3 – Premier entraînement

```powershell
python src/train.py
```

| À observer | Ce que je vois |
|---|---|
| Run ID | `96cc5dd470614a789a82bae8602cfdd0` (nom : *rogue-dolphin-209*) |
| Paramètres | `model_type = random_forest`, `n_estimators = 100`, `max_depth = 8`, `random_state = 42`, `test_size = 0.2`, `dataset_rows = 600` |
| Métriques | `mae_mad = 87 122.54`, `rmse_mad = 105 467.88`, `r2 = 0.9796` |
| Artefact | modèle **`houseprice_model`** (avec MLflow 3, il s'agit d'un *Logged Model* `m-…`, rangé dans `mlartifacts/1/models/m-…/artifacts/`) |

**Q1. Experiment vs Run.** Un *Experiment* (ici `HousePrice-AI`) est un dossier logique qui
regroupe tous les essais visant le même objectif. Un *Run* est **une** exécution précise du
script, avec ses propres paramètres, métriques et artefacts. Un Experiment contient N Runs.

**Q2. Exemples.** Paramètre : `n_estimators = 100` · Métrique : `rmse_mad = 105 467.88` ·
Artefact : le modèle `houseprice_model`.

**Q3. Pourquoi mieux que seulement `model.joblib` ?** Un `model.joblib` seul ne dit ni avec quels
réglages il a été entraîné, ni quelle performance il obtient, ni sur quelles données, ni quand.
Il est aussi écrasé à chaque entraînement. MLflow conserve chaque Run avec son contexte complet
(paramètres, métriques, tags, date, durée, code source, environnement du modèle). On peut donc
comparer les Runs, recharger n'importe quel modèle et le promouvoir dans le registre.

---

## Étape 4 – Comparaison de 4 configurations

| Run | model_type | n_estimators / max_depth | Run ID | MAE (MAD) | RMSE (MAD) | R² | Fait ? |
|---|---|---|---|---|---|---|---|
| 1 | random_forest | 100 / 8 | `96cc5dd4…` | 87 122.54 | 105 467.88 | 0.9796 | ✅ |
| 2 | **linear** | sans objet | `7076465f…` | **67 834.38** | **86 989.54** | **0.9861** | ✅ |
| 3 | random_forest | 50 / 4 | `4b744ae7…` | 104 198.10 | 125 556.95 | 0.9711 | ✅ |
| 4 | random_forest | 200 / 12 | `1f7c0766…` | 86 229.56 | 104 347.85 | 0.9801 | ✅ |

![Comparaison des 4 Runs dans MLflow](captures/01_comparaison_4_runs.png)

Ensuite, `params.yaml` a été remis à `random_forest / 100 / 8`.

**Meilleur Run : Run 2 (régression linéaire).** Il a le plus petit RMSE (≈ 86 990 MAD, environ
17 500 MAD de moins que le meilleur Random Forest), le plus petit MAE et le R² le plus élevé.
Les trois métriques vont dans le même sens, donc le choix ne repose pas sur une seule métrique.

**Q1. Quel Run est le meilleur ?** Le Run 2 (`linear`), meilleur sur le RMSE, le MAE et le R².

**Q2. Un modèle plus complexe est-il toujours meilleur ?** Non. Le prix synthétique dépend ici de
façon presque **linéaire** de la surface, du quartier, de l'âge, etc. Une régression linéaire
capture directement cette structure et extrapole bien. Une forêt découpe l'espace en
« marches » : elle approxime mal une relation linéaire continue et peut sur-apprendre. Passer de
100/8 à 200/12 n'apporte que ~1 % de RMSE en plus du temps de calcul, tandis que 50/4 sous-apprend
nettement. La complexité doit être justifiée par les données et validée par les métriques.

**Q3. Avec seulement le dernier `model.joblib` ?** On perdrait l'historique des autres essais,
les paramètres utilisés, les métriques obtenues (impossible de savoir qu'il y avait mieux), la
version des données, la date et le code. Il serait impossible de comparer les essais ou de
revenir à un modèle antérieur.

---

## Étape 5 – Model Registry

```powershell
python src/register_champion.py
```

```
Successfully registered model 'HousePriceRegressor'.
WARNING … Run with id 7076465f… has no artifacts at artifact path 'houseprice_model',
registering model based on models:/m-fcfc9484224449949c5c0ac24db30607 instead
Created version '1' of model 'HousePriceRegressor'.
Modèle enregistré : HousePriceRegressor, version 1
Alias champion -> version 1
```

(L'avertissement est normal avec MLflow 3 : le modèle est un *Logged Model* et non un artefact du
Run. L'enregistrement fonctionne.)

![Model Registry – HousePriceRegressor v1 avec l'alias champion](captures/02_model_registry_champion.png)

**Q1. Quel Run est devenu champion ?** Le Run `7076465f7e834bd786602d8a87c210fb`
(*skittish-koi-584*), c'est-à-dire la **régression linéaire**, et **pas** un Random Forest.
C'est la règle « plus petit RMSE » qui l'a désigné.

**Q2. Que se passe-t-il si on relance le script ?** Il cherche de nouveau le Run au plus petit
RMSE. S'il s'agit du même Run, MLflow crée tout de même une **nouvelle version** (version 2)
pointant vers le même modèle, et l'alias `champion` est **déplacé** vers cette dernière version.
Les versions s'accumulent (le script ne vérifie pas si le modèle est déjà enregistré). Si un
meilleur Run est apparu entre-temps, c'est lui qui devient la nouvelle version championne.

---

## Étape 6 – Git + DVC : versionner le dataset

```powershell
git init
dvc init
dvc add data/raw/house_prices.csv
git add .
git commit -m "Version initiale du projet avec dataset DVC"      # fa740df
python src/modify_dataset.py
dvc status          # data\raw\house_prices.csv.dvc: changed outs: modified
dvc add data/raw/house_prices.csv
git add .
git commit -m "Version 2 : mise à jour du dataset"               # 005d12f
```

Un `.gitignore` a été ajouté avant le premier commit pour exclure `.venv/`, `mlflow.db` et
`mlartifacts/`, comme le demandent les consignes de rendu. DVC a lui-même créé
`data/raw/.gitignore`, qui exclut le CSV de Git.

**Q1. Qu'est-ce qui a changé dans le fichier `.dvc` ?**

```diff
 outs:
-- md5: 56033209ca588e32bde6947e43ffcaae
-  size: 19077
+- md5: 06c6e5112bb666f04143c96a8fe5339a
+  size: 19690
   hash: md5
   path: house_prices.csv
```

Seuls l'empreinte **md5** et la **taille** changent. Le `.dvc` est un petit pointeur texte
versionné par Git. Le vrai fichier est rangé dans le cache DVC (`.dvc/cache`), à l'adresse
correspondant à son md5.

**Q2. Pourquoi les Runs de l'étape 5 ne sont-ils pas valables pour la version 2 ?** Ils ont été
entraînés et évalués sur la **v1** : tous les prix de la v2 sont 5 % plus élevés. Un modèle
entraîné sur la v1 sous-estimera systématiquement les prix v2, et ses MAE/RMSE (en dirhams) ne
sont pas comparables à ceux d'un modèle évalué sur la v2. Il faut ré-entraîner et ré-évaluer.
C'est ce que montre l'étape 8 : RF 100/8 passe d'un RMSE de 105 468 (v1) à 110 741 (v2).

---

## Étape 7 – Restaurer la version 1

> Note : le commit appelé « Versionner le dataset v1 » dans l'énoncé correspond ici au commit
> « Version initiale du projet avec dataset DVC » (`fa740df`).

![Preuve de restauration de la version 1](captures/05_restauration_v1.png)

| | Empreinte MD5 | Premier prix |
|---|---|---|
| **Version 1 restaurée** | `56033209CA588E32BDE6947E43FFCAAE` | **2 248 977** MAD |
| Version 2 (courante) | `06C6E5112BB666F04143C96A8FE5339A` | 2 361 426 MAD (= 2 248 977 × 1,05) |

L'empreinte de la v1 restaurée est identique à celle notée dans le `.dvc` du commit `fa740df` :
on retrouve exactement les mêmes données. On est ensuite revenu à la v2 avec
`git checkout HEAD -- …` puis `dvc checkout …`.

**Q1. Pourquoi la restauration fonctionne-t-elle sans Internet ?** Lors de chaque `dvc add`,
DVC copie le fichier dans son **cache local** `.dvc/cache/files/md5/…`. Git restaure l'ancien
pointeur `.dvc` (le md5), puis `dvc checkout` va chercher le fichier correspondant dans ce cache
sur le disque. Aucun remote n'est nécessaire.

**Q2. Et en équipe ?** Il faut configurer un **stockage distant partagé**
(`dvc remote add -d storage s3://…`, Google Drive, Azure, SSH, dossier réseau…), faire
`dvc push` après chaque `dvc add`, et `git push` pour les pointeurs. Les coéquipiers font
`git pull` puis `dvc pull` pour récupérer les données correspondant au commit.

---

## Étape 8 – Pipeline DVC

```powershell
dvc repro     # 1er : l'étape train s'exécute, dvc.lock est créé
dvc dag
dvc status    # Data and pipelines are up to date.
dvc repro     # 2e : Stage 'train' didn't change, skipping
```

![dvc dag](captures/04_dvc_dag.png)

Après `n_estimators: 150` dans `params.yaml` :

```
> dvc status
train:
        changed deps:
                params.yaml:
                        modified:           n_estimators
> dvc repro                         # l'étape train est relancée -> nouveau Run MLflow
> dvc params diff
Path         Param         HEAD    workspace
params.yaml  n_estimators  100     150
> dvc metrics show
Path                  mae_mad    model_type     r2      rmse_mad    run_id
metrics\metrics.json  91952.45   random_forest  0.9796  110916.4    30307dbf836f47cebe09a2e402e4f48d
```

Commit : `6c77124 Pipeline DVC : entraînement reproductible`.

> Remarque : `dvc repro` exécute la commande `python src/train.py` déclarée dans `dvc.yaml`.
> Il faut donc que le venv soit **activé**. Sinon c'est le Python global qui est utilisé
> (`ModuleNotFoundError: No module named 'yaml'`).

**Q1. Qu'est-ce qui déclenche la ré-exécution d'une étape ?** Un changement dans l'une de ses
dépendances déclarées : le hash d'un fichier `deps` (le dataset ou `src/train.py`), la valeur d'un
des `params` suivis dans `params.yaml`, la commande `cmd`, ou une sortie (`outs`) absente ou
modifiée. Sinon l'étape est sautée.

**Q2. À quoi sert `dvc.lock` ?** C'est l'**état figé** de la dernière exécution : les md5 exacts
des entrées (dataset, code), les valeurs des paramètres et les md5 des sorties (modèle,
métriques). DVC s'en sert pour savoir si quelque chose a changé. Versionné dans Git, il documente
précisément avec quoi le modèle courant a été produit.

**Q3. `dvc repro` vs `python src/train.py` ?** `python src/train.py` relance toujours
l'entraînement, sans rien vérifier ni enregistrer côté DVC. `dvc repro` compare l'état actuel à
`dvc.lock`, ne relance que ce qui est nécessaire, exécute les étapes dans l'ordre du DAG, met à
jour `dvc.lock` et place le modèle dans le cache DVC. C'est ce qui rend le résultat reproductible
et traçable.

---

## Étape 9 – Relier un Run à ses données

```powershell
Get-Content metrics\metrics.json
Select-String -Path dvc.lock -Pattern "md5"
git rev-parse --short HEAD
```

| Run ID (MLflow) | Empreinte du dataset (DVC) | Commit Git |
|---|---|---|
| `30307dbf836f47cebe09a2e402e4f48d` | `06c6e5112bb666f04143c96a8fe5339a` (dataset v2) | `6c77124` |

Ce Run est un Random Forest 150/8 entraîné sur la v2 du dataset : MAE = 91 952.45 MAD,
RMSE = 110 916.4 MAD, R² = 0.9796.

**Q1. Rôles.**
**Git** = versionne le **code**, la configuration (`params.yaml`, `dvc.yaml`) et les
**pointeurs** (`.dvc`, `dvc.lock`, `metrics.json`).
**DVC** = versionne les **données et modèles volumineux** (cache + remote) et **orchestre le
pipeline** reproductible.
**MLflow** = **mémoire des expériences** (paramètres, métriques, artefacts de chaque Run) et
**registre des modèles** (versions, alias `champion`).

**Q2. Retrouver un Run vieux de plusieurs mois.** Dans MLflow, on lit les paramètres et les
métriques du Run et on note son `run_id`. On cherche ce `run_id` dans l'historique Git de
`metrics/metrics.json` (`git log -S <run_id> -- metrics/metrics.json`), ce qui donne le commit.
On fait `git checkout <commit>`, ce qui restaure le code, `params.yaml` et `dvc.lock`, puis
`dvc checkout` (ou `dvc pull`) pour récupérer les données exactes dont le md5 figure dans
`dvc.lock`. `dvc repro` permet alors de rejouer l'expérience.

**Q3. Le meilleur R² suffit-il pour la production ?** Non. Le R² est relatif et sans unité. Il
faut aussi regarder les erreurs en dirhams (MAE, RMSE) au regard du besoin métier, la stabilité
(validation croisée, plusieurs graines) et la performance sur des données récentes (dérive : la
v2 montre que les prix évoluent). Il faut aussi tenir compte de l'équité entre quartiers, de
l'interprétabilité, du temps d'inférence, de la taille du modèle et de la robustesse aux valeurs
manquantes ou aberrantes. Il faut enfin pouvoir reproduire et tracer le modèle (données et code
connus). Ici, R² = 0,986 laisse quand même une erreur moyenne d'environ 68 000 MAD.

**Q4. Pourquoi relier un Run à la version des données ?** Les mêmes paramètres et le même code
donnent des résultats différents sur des données différentes (v1 → v2 : RMSE 105 468 → 110 741).
Sans ce lien, on ne peut ni reproduire un résultat, ni comparer honnêtement deux Runs, ni
expliquer une dégradation, ni auditer un modèle en production. **Amélioration :** journaliser
dans MLflow le md5 du dataset et le commit Git comme tags du Run
(`mlflow.set_tag("data_md5", …)`, `mlflow.set_tag("git_commit", …)`).

---

## Historique Git

```
6c77124 Pipeline DVC : entraînement reproductible
005d12f Version 2 : mise à jour du dataset
fa740df Version initiale du projet avec dataset DVC
```

## Tous les Runs MLflow de l'expérience

![Liste des Runs](captures/03_liste_runs.png)

| Run | Origine | Données | Config | RMSE (MAD) |
|---|---|---|---|---|
| `96cc5dd4…` | étape 3 | v1 | RF 100/8 | 105 467.88 |
| `7076465f…` | étape 4 – **champion** | v1 | linear | **86 989.54** |
| `4b744ae7…` | étape 4 | v1 | RF 50/4 | 125 556.95 |
| `1f7c0766…` | étape 4 | v1 | RF 200/12 | 104 347.85 |
| `be5dd121…` | étape 8 – 1er `dvc repro` | v2 | RF 100/8 | 110 741.30 |
| `30307dbf…` | étape 8 – après `n_estimators: 150` | v2 | RF 150/8 | 110 916.40 |
