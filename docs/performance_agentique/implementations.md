# Quatre améliorations de la performance agentique

12 décembre 2026 · État de travail basé sur `f52ca37` · Windows · Python 3.12.16

**Pour les tâches dont les lectures sont connues à l’avance, préparer le lot réduit les appels.** Sur trois répétitions avec GPT‑5.5, la médiane passe de deux requêtes à une et de 2 091 à 1 678 jetons. Quand le modèle choisit lui-même les lectures, la consigne de regroupement seule ne procure ici aucun gain. Pour tout projet, la décision de publier un résultat peut désormais utiliser `result.verified` avec une règle métier propre au projet.

[Audit initial](README.md) · [Données avant](mesures.json) · [Données après](mesures-apres.json) · [Exemple d’intégration](../../README.md#verify-a-task-and-group-independent-reads)

## Ce qui change dans les projets

| Chantier | Comportement du moteur | Intégration dans une application |
|---|---|---|
| P0 · Validation | Le résultat vérifié exige un validateur déterministe ou externe, effectivement exécuté, et une correspondance des empreintes du texte et de la sortie structurée. | Fournir une `AcceptancePolicy`, préciser `required_tools` si une lecture est indispensable et contrôler les valeurs attendues. Utiliser `result.verified` avant toute publication automatique. |
| P0 · Comptabilité | Un enregistrement par invocation admise, même en cas d’erreur. Les complétions publiées par le fournisseur et celles simplement renvoyées suivent le même chemin. | Suivre `llm_calls`, `usage` et, avec un budget, `llm_budget_usage`. Rapprocher `journal_call_id` du champ `correlation_id` du journal. |
| P1 · Lectures | `independent_read=True` signale un outil compatible. `initial_reads` prépare un lot dédupliqué avant le premier appel de l’acteur. | Réserver la déclaration aux lectures sans effet de bord, dont l’ordre ne change pas la réponse. Conserver les étapes dépendantes dans la boucle du modèle. |
| P1 · Stockage | SQLite utilise WAL et réemploie la connexion pendant l’exécution sur le même thread. Les sauvegardes structurées longues réutilisent une partie immuable de l’historique. | Les nouveaux réglages sont actifs par défaut. Vérifier la compatibilité des lecteurs et des sauvegardes avec les fichiers auxiliaires. |

### P0 · Distinguer une validation métier d’une réponse plausible

- [La politique](../../agent_core/acceptance.py) vérifie que les outils exigés ont réussi. Une réponse exacte obtenue après un appel aux arguments invalides échoue désormais au contrôle de présence des preuves. Le statut de la tentative reste dans `candidate.observations`. Seules les observations réussies alimentent `candidate.evidence_ids`. Une preuve citée mais indisponible rend le verdict positif non concluant.
- `candidate.has_observation` compare le nom de l’outil et, selon les paramètres fournis, les arguments JSON, le contenu exact et la révision de l’environnement. Un résultat modifié après validation perd son statut vérifié. Un avis de modèle seul reste insuffisant.
- Le contrôle porte sur une fenêtre récente de 100 enregistrements au maximum. Pour une tâche plus longue, prévoir un validateur qui consulte aussi la source métier. Une application sans validateur peut continuer à produire des résultats exploitables avec `ok=True` et `verified=False`.
- Donner à la règle une version stable et la changer à chaque modification de sa logique. La bibliothèque ne déduit pas la sémantique du code Python. Une modification de politique ou d’options conversationnelles empêche de réutiliser le même identifiant de tâche. Pour les anciennes exécutions sans empreinte de politique, démarrer une nouvelle exécution avant d’appliquer une politique versionnée.
- Les exemples et le banc de mesure emploient ces règles. Les projets consommateurs restent inchangés. Pour un agent de poésie, une règle minimale pourrait vérifier la lecture du thème, le type et le caractère non vide du poème. La qualité littéraire demande un critère d’évaluation distinct.

### P0 · Réconcilier usage, journal et budgets

Les [sondes](sondes.py) retrouvent le même nombre de jetons dans les dix paires résultat–journal. Avec les fournisseurs simulés, les modes direct et investigation rapportent respectivement 36 et 72 jetons dans les deux variantes de publication. Les appels mémoire sont inclus. Un rejet avant invocation ne crée pas de faux appel facturé. Le champ `failed` identifie une invocation en erreur.

Les jetons réservés par le budget servent à contrôler la capacité restante. Les champs `reported_input_tokens` et `reported_output_tokens` additionnent les usages communiqués. Un usage manquant, une nouvelle tentative ou une réservation sans réponse après interruption peut rendre le total exact indisponible. Dans ce cas `usage.total_tokens` vaut `null`. Les compteurs de requêtes physiques et leur complétude dépendent de l’instrumentation du fournisseur. Ces mesures ne constituent pas une facture.

### P1 · Grouper les lectures et préserver la reprise

[Le lot initial](../../agent_core/structured_tasks.py) conserve la première occurrence de chaque couple outil–arguments, après normalisation JSON. Chaque lecture passe individuellement par le contrôle du schéma, la politique, le budget d’outils, le délai et les points de reprise. Le traitement reste séquentiel. Le regroupement évite des allers-retours avec le modèle. Une lecture en attente reprend au bon emplacement. Une action dont le résultat est ambigu reste bloquée pour réconciliation.

### P1 · Préserver les écritures durables

[SQLite](../../agent_core/execution_journal.py) conserve une transaction par événement et `synchronous=FULL`. Le nombre de transactions du scénario à 24 lectures reste de 324. Les ajouts au journal passent de 2 801 à 876 ms cumulées en médiane. Le test vérifie la visibilité de chaque écriture depuis une autre connexion avant la fin de la tâche.

[Le stockage JSON](../../agent_core/run_store.py) sérialise en format compact. Pendant une exécution structurée sous verrou, chaque tranche d’au moins douze nouveaux éléments cumulés dans les messages, outils et appels peut produire un nouveau fichier d’historique. Le moteur écrit d’abord ce fichier, puis remplace atomiquement `state.json`, qui contient son empreinte et les éléments récents. Le lecteur vérifie l’empreinte au chargement. Les corrections de l’historique forcent sa reconstruction. Les états en attente et terminaux sont autonomes. Le code sait lire les anciens instantanés complets.

Le registre des verrous utilise des références faibles. Les écritures physiques, l’amplification sur le disque et les pannes matérielles restent hors mesure. Les réécritures périodiques de l’historique complet et la vérification des empreintes ont encore un coût pour les très longs traitements. Sauvegarder l’intégralité du répertoire au repos. Pour un déploiement avec d’anciens lecteurs, utiliser `JsonFileRunStore(path, incremental=False)`. Le journal classique est disponible avec `SqliteExecutionJournal(path, wal=False)` lorsque la base est au repos.

## Mesures avec GPT‑5.5 réel

Azure a identifié le modèle `gpt-5.5-2026-04-24`. Le [test reproductible](../../tests/test_live_gpt55_performance.py) utilise trois cellules synthétiques de valeurs 17, 23 et 31. L’oracle indépendant exige la réponse 71 et vérifie chaque observation. La répétition du même identifiant doit rendre le résultat mémorisé sans nouvelle lecture ni nouvelle requête. Chaque essai est limité à quatre requêtes, trois lectures, 12 000 jetons comptabilisés dont au plus 1 500 en sortie et 90 secondes. L’effort demandé est `low`.

| Trois répétitions par variante | Vérifiés | Requêtes médianes | Entrée médiane | Sortie médiane | Total médian | Temps médian |
|---|---:|---:|---:|---:|---:|---:|
| Choix du modèle | 3/3 | 2 | 2 026 | 65 | 2 091 | 2,689 s |
| Consigne de regroupement | 3/3 | 2 | 2 067 | 65 | 2 132 | 2,913 s |
| Lot initial préparé | 3/3 | 1 | 1 674 | 4 | 1 678 | 1,345 s |

L’ordre des variantes change à chaque bloc. Sur ce cas, le lot préparé économise **19,8 % de jetons médians** et **50,0 % de temps médian** par rapport au choix du modèle. GPT‑5.5 regroupait déjà les lectures spontanément. Les neuf essais représentent 15 requêtes et 17 703 jetons déclarés. Deux contrôles isolés du lot préparé, avant et après la comparaison, ajoutent deux requêtes et 3 386 jetons. Le dernier vérifie aussi la correspondance des identifiants du journal.

La première ressource Azure a renvoyé une erreur 404 pour GPT‑5.5 et GPT‑5.4-mini. Le déploiement GPT‑5.5 indiqué ensuite a fourni toutes les réponses du tableau. Les échecs de connexion et de déploiement n’entrent pas dans ces durées ni dans les totaux d’usage déclaré. Aucune conclusion comparative sur GPT‑5.4-mini. Une tâche arithmétique et trois répétitions par variante ne mesurent pas la qualité métier de l’ensemble des projets.

## Mesures locales

Le [banc déterministe](../../examples/benchmark_scaling.py) exécute cinq répétitions par scénario, graine 31, avec un répertoire neuf à chaque fois. Les 50 exécutions après modification ont toutes été vérifiées. La référence de l’audit comportait 45 exécutions. Les contrôles après modification comparent aussi les arguments et le contenu de chaque lecture. L’ordre aléatoire des scénarios a changé avec l’ajout du lot initial. Les mesures couvrent `service.execute`, hors initialisation du service, réseau et inférence.

| Scénario | Appels après | Durée médiane avant | Après | Ko JSON cumulés avant | Après |
|---|---:|---:|---:|---:|---:|
| 1 lecture | 2 | 280 ms | 138 ms | 102 | 76 |
| 4 lectures | 5 | 733 ms | 338 ms | 398 | 194 |
| 12 lectures en série | 13 | 1 906 ms | 889 ms | 2 042 | 546 |
| 12 lectures groupées par le modèle | 2 | 1 220 ms | 563 ms | 1 006 | 389 |
| 12 lectures préparées par l’application | 1 | — | 542 ms | — | 380 |
| 24 lectures en série | 25 | 3 834 ms | 1 776 ms | 6 840 | 1 200 |
| 4 lectures supervisées | 7 | 912 ms | 427 ms | 641 | 310 |
| 4 lectures avec réflexion systématique | 11 | 1 108 ms | 508 ms | 854 | 365 |
| 4 lectures avec contrat JSON | 6 | 768 ms | 364 ms | 470 | 226 |
| 4 lectures avec LangGraph | 5 | 727 ms | 344 ms | 399 | 194 |

À 24 lectures, le temps baisse de **53,7 %** et le volume JSON cumulé de **82,5 %**. Le nombre d’écritures atomiques passe de 127 à 135 avec les fichiers d’historique. Les volumes incluent chaque nouvelle écriture de ces fichiers et de `state.json`, en ko décimaux, hors journal et artefacts. La comparaison regroupe les effets de plusieurs modifications. Elle ne permet pas de chiffrer isolément l’effet du WAL.

### Concurrence entre projets

La [sonde de concurrence](concurrence.py) exécute huit tâches par bloc, trois blocs par configuration, avec un espace de noms par projet. Les 120 tâches ont produit un résultat vérifié. Le débit est la médiane des trois blocs et le p95 correspond au 23ᵉ des 24 temps triés, hors file d’attente.

| Travailleurs et racines | Débit initial | Débit final | p95 initial | p95 final |
|---|---:|---:|---:|---:|
| 1, commune | 3,90/s | 7,86/s | 270 ms | 132 ms |
| 2, commune | 3,93/s | 8,63/s | 678 ms | 361 ms |
| 4, commune | 3,80/s | 7,94/s | 1 847 ms | 1 007 ms |
| 8, commune | 3,88/s | 8,57/s | 2 061 ms | 933 ms |
| 4, distinctes | 4,89/s | 9,22/s | 868 ms | 479 ms |

Le débit avec une racine commune plafonne vite sur cet hôte. Quatre travailleurs et des racines distinctes offrent le débit le plus élevé de cette petite série. Mesurer aussi la file d’attente et les quotas du fournisseur avant de retenir un niveau de concurrence en production.

## Vérifications et reproduction

- 538 tests locaux réussis, dont 30 nouveaux, avec 86,27 % de couverture combinée lignes et branches. Les 31 tests marqués `live_llm` sont exclus de ce décompte. Seuls les scénarios Azure décrits ci-dessus ont été lancés en réel.
- Deux tests du projet consommateur `agent-core-exemple` réussis. Aucun fichier de ce projet n’a été modifié.
- [Validation et comptabilité](../../tests/test_runtime_accounting.py), [lectures et reprises](../../tests/test_independent_reads.py), [stockage et interruption d’une écriture](../../tests/test_incremental_run_store.py). Ruff et mypy passent sur le code contrôlé.
- La version importée est celle du dépôt. Le lanceur du venv local cible une installation absente. Comme pour la référence, les tests utilisent Python 3.12.16 disponible sur l’hôte et les dépendances de `.venv/Lib/site-packages`.

Depuis la racine du dépôt, avec les dépendances de développement installées, les commandes suivantes exécutent les contrôles locaux.

```powershell
python -m pytest -m "not live_llm" --cov=agent_core
python -m examples.benchmark_scaling --seed 31 --repetitions 5 --json artifacts/scaling-after.json
python -m docs.performance_agentique.concurrence
python -m docs.performance_agentique.sondes
python -m mypy agent_core
ruff check agent_core tests examples docs/performance_agentique
```

Le test Azure est facultatif et payant. Il lit la configuration Azure OpenAI déjà fournie au processus ou au fichier local `.env`. Le modèle doit être déployé sous le nom indiqué. Chaque lancement ci-dessous exécute les trois variantes une fois. Le rapport alterne leur ordre sur trois blocs.

```powershell
$env:AGENT_CORE_LIVE_READ_MODEL = "gpt-5.5"
python -m pytest -q -s --tb=short --show-capture=no tests/test_live_gpt55_performance.py
Remove-Item Env:AGENT_CORE_LIVE_READ_MODEL
```
