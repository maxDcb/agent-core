# Mémoire conversationnelle après les six chantiers

12 décembre 2026 · Branche `codex/agentic-memory` · Windows · Python 3.12.16

**Le scénario de référence reste correct après une correction et un changement de sujet.** Les deux dialogues GPT‑5.5 synchrones ont consommé 9 707 jetons sur 12 appels. Le [point de départ](memoire.md) utilisait 13 244 jetons sur 16 appels. Le nouveau scénario déclare explicitement à l’application les valeurs déjà fournies par l’utilisateur. Le gain mesuré suppose cette intégration.

[Mesures avant](memoire-mesures.json) · [Mesures après](memoire-apres.json) · [Sondes](memoire.py) · [Contrat d’intégration](../memory_and_artifacts.md)

## Ce qui a changé

| Priorité | Comportement | Contrôle |
|---|---|---|
| P0.1 | Le verdict, le candidat, la politique, les références aux preuves et les révisions disponibles accompagnent le bloc et l’échange final. Le synthétiseur reçoit le statut des réponses utilisables. Le texte rejeté reste dans le bloc brut et sa relecture affiche une mise en garde. | La même proposition de salle est visible deux fois après acceptation et zéro fois après rejet. Reprise avec journal effacé, mode direct sur les deux moteurs et investigation. |
| P0.2 | `MemoryUpdate` enregistre faits, contraintes et tâches avec une source et un tour daté. Un conflit suspend la valeur. Une correction ou révocation explicite change son état. | 32 remplace 24 dans les projections à 5, 25 et 100 tours. Une révocation retire la valeur active. Les tests simulent une panne, une omission et une reprise d’outil. |
| P1.1 | `adaptive` choisit le traitement local pour les confirmations simples et les mises à jour explicites sans conflit. Les décisions complexes gardent une synthèse bornée. | Une seule copie de la réponse dans chacune des 400 requêtes synthétiques de mémoire. Le mode, la cause et la dégradation figurent dans les métadonnées. |
| P1.2 | La sélection combine clés exactes, mots, épinglage et récence après filtrage par espace, fil, portée, révision et, pour les faits validés, politique. | La référence reste visible aux cinq tours suivants dans chacun des trois scénarios de perte. Les tests contrôlent la séparation des projets et des fils ainsi que la limite de taille. |
| P1.3 | Écriture de segments immuables par lots de 16 entrées, manifeste atomique et contrôle de révision. La seconde transaction regroupe journal et compaction. La réconciliation indexe les échanges et tours. | Reconstruction complète de 100 puis 2 000 tours, écriture concurrente obsolète, cinq points d’interruption, segment manquant ou altéré et export monofichier. |
| P2 | `memory_async=True` enregistre d’abord un résumé local. Seule la génération encore courante peut recevoir le complément du modèle. La mémoire respecte le budget global, son délai et ses propres limites de jetons. | Une correction intercalée rend l’ancienne synthèse obsolète. Le rapport du travail différé conserve ses appels et le cumul avec le parent. Un budget épuisé bloque l’appel. |

La mémoire structurée concerne les sessions de `ConversationAgent`. Les tâches autonomes sans fil ne créent pas de mémoire conversationnelle. Les applications doivent déclarer les éléments durables via `RunOptions.memory_updates` ou un validateur indépendant. La révocation modifie le contexte actif. Le texte historique reste disponible pour audit.

## Mesures Azure

L’acteur GPT‑5.5 a reçu les mêmes quatre consignes françaises sur un atelier. Le modèle a confirmé la référence BERYL-391, 24 participants et 6 places par table, puis une correction à 32. Après une question indépendante, un validateur déterministe a exigé exactement `BERYL-391|6`. L’application a fourni les trois valeurs initiales et la correction via `MemoryUpdate`. Elle n’a fourni aucun calcul ni réponse attendue à l’acteur.

| Fenêtre | Traitement | Vérifiés | Appels | Jetons | Somme des temps de réponse | p50 / p95 par tour |
|---|---|---:|---:|---:|---:|---:|
| 16 000 | Avant | 4/4 | 8 | 6 043 | 20,739 s | 5,22 / 5,44 s |
| 16 000 | Adaptatif | 4/4 | 6 | 4 177 | 11,907 s | 2,95 / 4,90 s |
| 256 | Avant | 4/4 | 8 | 7 201 | 17,341 s | 4,14 / 5,18 s |
| 256 | Adaptatif | 4/4 | 6 | 5 530 | 12,132 s | 2,68 / 5,96 s |
| 256 | Adaptatif et différé | 4/4 | 6 | 5 552 | 5,165 s | 1,25 / 1,71 s |

Le fournisseur a déclaré `gpt-5.5-2026-04-24` pour ces appels. Les deux dialogues synchrones consomment ensemble 26,7 % de jetons en moins et prennent 36,9 % de temps en moins. La p95 de la petite fenêtre augmente sur cette exécution. Avec seulement quatre observations par ligne, la p95 au rang supérieur est le maximum. Ces résultats illustrent un scénario précis et ne prédisent pas les gains sur d’autres projets.

En mode différé, les deux synthèses GPT‑5.5 ont été appliquées. Le script attend chaque publication après avoir chronométré la réponse. Le temps cumulé atteint **13,069 s en incluant les travaux différés**. Le test de deux tours réellement rapprochés utilise un fournisseur simulé bloqué par un événement pour garantir l’ordre d’arrivée.

Un contrôle séparé a utilisé GPT‑5.5 pour l’acteur et le déploiement GPT‑5.4‑mini configuré dans agent-core pour la mémoire. Les deux requêtes mémoire ont échoué. Les quatre réponses sont restées vérifiées avec la mémoire locale. L’usage est incomplet, donc le contrôle est exclu des comparaisons de coût et de qualité des modèles mémoire.

## Stockage et temps locaux

Deux séries de 100 tours par fenêtre, dans l’ordre 16 000, 2 048, 2 048, 16 000. Fournisseur simulé, sessions sur disque, synthèse à chaque tour. Les percentiles regroupent les 200 observations par fenêtre. Les octets correspondent à une série de 100 tours.

| Mesure | Avant | Après |
|---|---:|---:|
| Chargements complets par série | 400 | 100 |
| Publications du fichier principal | 300 | 200 |
| Nouveaux segments | 0 | 18 |
| Octets de session écrits, fenêtre 16 000 | 60 204 616 | 6 738 995 |
| Temps p50 / p95, fenêtre 16 000 | 106,31 / 183,55 ms | 91,98 / 162,20 ms |
| Temps p50 / p95, fenêtre 2 048 | 124,95 / 192,02 ms | 111,69 / 164,82 ms |
| Réconciliation médiane à 2 000 tours déjà chargés | 155,52 ms | 19,10 ms |

Les écritures de session incluent les nouveaux segments. Elles excluent les traces, artefacts et journaux d’exécution. Le contrôle de révision relit toujours le fichier principal à chaque publication. La lecture initiale reconstruit tout le fil et le calcul des empreintes parcourt encore les listes. Le test à 2 000 tours vérifie un état synthétique reconstruit et cinq réconciliations, sans exécuter 2 000 appels au modèle.

Le stockage des artefacts utilisait déjà un manifeste et des morceaux dédupliqués. Sur 100 tours à fenêtre 2 048, les 3 340 519 octets logiques d’archives correspondent à 540 668 octets effectivement écrits, métadonnées incluses. Aucun gain avant/après n’est attribué à cette différence de métrique.

**Sauvegarde** — Copier le répertoire complet de chaque session au repos, y compris `segments/`. Les clients anciens ne savent pas lire le manifeste. Pour revenir au format monofichier, charger puis enregistrer avec `JsonFileSessionStore(..., incremental=False)`.

## Vérification et reproduction

La suite locale a réussi 565 tests, avec 86,67 % de couverture. Les 31 tests marqués `live_llm` sont exclus de ce total. Les contrôles Azure ont été exécutés séparément. Ruff et mypy passent. Le lanceur du venv local étant inutilisable sur cette machine, le contrôle a employé Python 3.12.16 et les dépendances du venv.

```powershell
python -m pytest -m "not live_llm" --cov=agent_core
python -m docs.performance_agentique.memoire --json artifacts/memory-local-after.json
```

Les commandes suivantes entraînent des appels facturables. Elles utilisent les variables Azure du processus. Le contrôle à deux modèles requiert aussi `MEMORY_AZURE_OPENAI_ENDPOINT`, `MEMORY_AZURE_OPENAI_API_KEY` et, si nécessaire, `MEMORY_AZURE_OPENAI_API_VERSION`.

```powershell
python -m docs.performance_agentique.memoire --live --json artifacts/memory-live-after.json
python -m docs.performance_agentique.memoire --deferred-live --json artifacts/memory-deferred-after.json
python -m docs.performance_agentique.memoire --split-live --json artifacts/memory-split-after.json
```
