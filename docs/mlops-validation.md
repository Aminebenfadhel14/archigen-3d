# Préparation à la validation MLOps · ArchiGen-3D

Audit du 27 novembre 2026. Le cahier des charges de Sonia Gharsalli demande des slides, dont les interfaces MLflow et Prefect ou Airflow, ainsi qu’une démonstration de dix minutes couvrant l’ingestion, l’entraînement, le déploiement, la prédiction et le monitoring. La grille ci-dessous compare ces exigences au checkout intégré. Le `main` GitHub vérifié est `f41a494`. Le checkout local est basé sur `4069fe7` et contient des modifications qui restent à intégrer.

## Première étape d’implémentation

Le pipeline candidat Pix2Pix valide les trois splits avant l’entraînement. L’entraînement écrit le checkpoint sélectionné sur la validation sous `outputs/mlops/pix2pix/candidate.pth` et l’enregistre comme artefact MLflow. L’évaluateur exige ce fichier, utilise la configuration du générateur pour reconstruire le réseau et écrit `candidate.onnx` et `metrics.json` dans le même dossier. Le rapport d’évaluation inclut les empreintes SHA-256 du checkpoint et de l’export. Le modèle servi et les versions existantes du registre ne sont pas remplacés par ce pipeline.

Avec les dépendances d’entraînement et DVC installés, la commande suivante rejoue le graphe dans un dossier isolé. Elle utilise deux images d’entraînement, une de validation et une de test, une époque et un générateur allégé. Elle valide le raccordement des étapes et l’export, pas la qualité d’un candidat de production.

```powershell
python scripts/smoke_pix2pix_pipeline.py
```

Vérification locale du 27 novembre 2026. La validation DVC a contrôlé les 606 images CMP. Le smoke test a produit un checkpoint, un export vérifié avec ONNX Runtime et un rapport sur une image de test. En retirant cette image du dossier isolé, le graphe s’est arrêté à la validation. Après restauration, DVC a réutilisé les sorties d’entraînement et d’évaluation déjà validées. La suite Python a réussi 177 tests.

Pour afficher les exécutions et les logs dans Prefect, installer `requirements-mlops.txt` et les dépendances d’entraînement dans un environnement Python dédié. Les versions de FastAPI et Starlette sont fixées pour le serveur Prefect. Cet environnement est distinct de celui de l’API ArchiGen. Lancer le serveur et le smoke test dans deux terminaux avec le même environnement activé.

```powershell
python -m prefect server start --host 127.0.0.1 --port 4200
```

```powershell
$env:PREFECT_API_URL = 'http://127.0.0.1:4200/api'
python scripts/smoke_pix2pix_pipeline.py --prefect
```

Dans [Prefect](http://127.0.0.1:4200/), ouvrir **ArchiGen Pix2Pix candidate**. Les étapes `validate_data`, `train_model` et `evaluate_and_export` transmettent les logs DVC à l’interface. Un code de sortie non nul marque la tâche et le flow en échec et empêche les étapes suivantes de démarrer. Après correction, relancer le flow sur le même dossier pour réutiliser les étapes dont les entrées et sorties sont valides. Pour le pipeline complet, exécuter `python scripts/run_pix2pix_flow.py` depuis le dépôt avec les données CMP complètes. L’option `--cron` active un planning explicite. Elle ne constitue pas un déclencheur de réentraînement sur dérive.

### Preuves Prefect du 28 novembre 2026

- [Exécution complète](http://127.0.0.1:4200/runs/flow-run/8d1fafd5-2f53-4235-a0bd-540be14adaaa). Les trois tâches sont `Completed`. L’entraînement a journalisé son run dans la base MLflow isolée du smoke test. ONNX Runtime a chargé le candidat et produit une image de taille `1 × 3 × 256 × 256`.
- [Échec contrôlé](http://127.0.0.1:4200/runs/flow-run/f1697ebe-4b24-4480-8b81-0a4dcac50438). Après retrait de l’image de test, `validate_data` est la seule tâche créée et elle est `Failed`. Les logs identifient le split vide.
- [Reprise](http://127.0.0.1:4200/runs/flow-run/32bff18e-5ba4-4e5a-bcb9-6da4be91ac8e). Après remise de l’image, les trois tâches sont `Completed`. Les logs montrent que DVC réutilise l’entraînement et l’export, dont les dépendances sont revenues à leur état validé.

## État des huit points lors de l’audit initial

| Point | État et preuve | Critère de clôture |
| --- | --- | --- |
| 1. Projet et architecture | Démontrable. L’API locale répond sur `/health`, avec les modèles de plan et de façade chargés. Le rapport décrit la chaîne plan, segmentation, géométrie et studio. | Montrer un plan téléversé, le résultat éditable et la chaîne de traitement. |
| 2. Git et DVC | Partiel. Les commits, les branches, les pointeurs DVC et `configs/params.yaml` existent. Le profil `runtime` vérifie les trois ONNX. La configuration partagée ne donne pas de remote utilisable pour les données d’entraînement. Les remotes détectés ciblent des dossiers de ce PC. | Restaurer le jeu d’entraînement depuis le compte d’un coéquipier. Montrer l’EDA, le prétraitement et la version des données utilisée par le run présenté. |
| 3. Expériences MLflow | Démontrable. La base locale totalise 40 runs, dont 32 terminés, 5 en échec et 3 marqués `RUNNING`. Elle contient 15 expériences hors `Default`. Les 40 runs ont des paramètres et 38 ont des métriques. | Ouvrir deux runs comparables et montrer paramètres, courbes, protocole et artefacts. |
| 4. Model Registry | Partiel. Le registre contient 5 modèles et 7 versions. Il attribue `Production`, `champion` et `production` à V3 dans sa famille, alors que l’application sert Pix2Pix EMA par défaut et propose V3 en option. Le backend charge des artefacts sélectionnés par sa configuration, sans suivre automatiquement ces alias. | Identifier le modèle réellement servi, aligner les libellés ou expliquer leur portée par famille, puis démontrer promotion, mise en service, contrôle de santé et rollback. |
| 5. Orchestration | Manquant. `dvc repro --dry` montre le graphe déclaré. Aucune interface Prefect ou Airflow n’a été trouvée dans le checkout ni dans `origin/main`. | Montrer un vrai flow avec dépendances, états, logs, échec contrôlé et reprise. |
| 6. CI | Configurée. GitHub Actions exécute Flake8, Pytest, les tests frontend et le build sur `main` et `develop`. Il existe aussi un workflow de restauration des poids depuis un clone propre. L’exécution distante du candidat à soumettre reste à vérifier. | Montrer un run vert relié au commit livré, avec tests unitaires et intégration de l’API. |
| 7. CD et CT | Manquants pour le parcours demandé. Compose décrit les services et `docker compose config` les reconnaît. Son moteur était arrêté pendant l’audit. Les workflows d’expériences sont déclenchés manuellement. | Versionner l’image dans un registre, déployer vers staging puis production et démontrer le rollback. Déclencher l’entraînement sur une nouvelle version des données ou un seuil documenté, avec validation avant promotion. |
| 8. Monitoring | Partiel. `/health` et `/metrics` répondent. Les compteurs et la moyenne sont en mémoire et portent sur toutes les requêtes HTTP 200, y compris celles hors inférence. Aucune pile Prometheus, Grafana ou Evidently n’a été trouvée. | Ajouter latence et erreurs par endpoint, métriques CPU/RAM/GPU, suivi de signaux modèle, détection de dérive sur une référence et alerte avec preuve de déclenchement. |

## Verrou de reproductibilité constaté à l’audit initial

Le jeu CMP local passe la validation de 606 images, réparties en 400 train, 100 validation et 106 test. Le graphe DVC déclare `models/saved/generator_best.pth` en sortie puis `models/saved/generator.onnx` comme export. Le script actuel entraîne et écrit `generator_perceptual_best.pth` et, selon la configuration, `generator_perceptual_ema_best.pth`. L’évaluateur lit par défaut `generator_perceptual_best.pth` et exporte `generator_enhanced.onnx`. Il peut évaluer des poids initialisés si le checkpoint et son repli manquent. Des fichiers historiques présents dans le checkout peuvent masquer ces écarts.

Avant la démo, isoler un candidat Pix2Pix, relier explicitement la configuration et les chemins de bout en bout, faire échouer l’évaluation si le checkpoint manque, puis vérifier le nouveau lockfile depuis un clone propre. Ajouter le prétraitement reproductible au graphe si les données restaurées sont brutes, et documenter une image d’entraînement. Garder les entraînements diffusifs longs dans leur protocole Kaggle distinct.

## Démonstration de dix minutes

| Temps | À montrer |
| --- | --- |
| 0:00–1:00 | Architecture et problème. Montrer la chaîne du plan à la façade sur un cas réel. |
| 1:00–2:30 | Commit Git, données DVC, configuration et récupération des artefacts. |
| 2:30–4:45 | Flow d’ingestion et d’entraînement. Montrer un échec contrôlé et ses logs, puis le run réussi. Utiliser un petit run de démonstration si l’entraînement complet dépasse le créneau. |
| 4:45–6:30 | Deux expériences MLflow, paramètres, métriques et version du candidat. Expliquer son passage vers le modèle servi. |
| 6:30–8:00 | Déploiement, endpoint de prédiction, modèle effectivement chargé et preuve de CI. |
| 8:00–10:00 | Tableau de bord système, signal de dérive modèle et traitement d’une alerte. |

**Vérifiable aujourd’hui.** Le [studio](http://127.0.0.1:3000/#studio), [Swagger](http://127.0.0.1:8000/docs), les [métriques API](http://127.0.0.1:8000/metrics) et [MLflow](http://127.0.0.1:5000/) sont les points d’entrée locaux. Les 10 tests API de `backend/tests/` ont réussi pendant cet audit. Dans MLflow, ouvrir `finetune_cad_aug_12ep` (`ebe8add5…`) pour les courbes de segmentation et `resilient-shoat-161` (`5a354d24…`) pour V3. Comparer les variantes de façade entre elles sur le même protocole. Les mesures hors ligne du rapport ne mesurent pas la dérive en production.

**Ordre de clôture.** Reproduire le pipeline et le jeu de données sur une deuxième machine. Brancher le flow Prefect et démontrer les erreurs. Relier le registre aux déploiements et à un rollback. Instrumenter le système, puis démontrer une dérive avec une alerte et un déclencheur CT. Actualiser les slides une fois les captures et logs disponibles.
