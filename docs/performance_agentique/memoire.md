# Mémoire et performance agentique avant les six chantiers

> Ce diagnostic décrit la révision `95bfb95`. Les [résultats après implémentation](memoire-implementation.md) détaillent le comportement actuel et les changements apportés aux sondes. Les octets d’archives de ce diagnostic représentent le contenu logique, avant déduplication.

12 décembre 2026 · agent-core 0.7.0 · révision `95bfb95` · Windows · Python 3.12.16

**La priorité est de transmettre le verdict métier à la mémoire, puis de rendre la synthèse sélective.** Aujourd’hui, une réponse rejetée et une réponse acceptée peuvent produire exactement la même entrée de synthèse. Sur deux dialogues courts, la mise à jour par GPT‑5.5 a consommé 69,0 % des jetons et 72,7 % du temps écoulé. Les conversations longues présentent une seconde source de coût liée aux réécritures de la session et des archives.

[Mesures brutes](memoire-mesures.json) · [Sondes reproductibles](memoire.py) · [Optimisations précédentes](implementations.md)

## 1. Ce que voit l’agent

| Étape | Fonctionnement observé | Conséquence |
|---|---|---|
| Début du tour | Le [gestionnaire de session](../../agent_core/session_manager.py#L103) charge le fil sous verrou, dans son espace de noms. Il [réconcilie](../../agent_core/session_manager.py#L292) les éléments manquants sans nouvelle inférence. | La reprise conserve les échanges bruts. Le contrôle parcourt aussi les anciens tours déjà complets. |
| Construction de la requête | [ContextAssembler](../../agent_core/context_assembler.py#L55) combine les instructions, la dernière note de continuité, un historique récent et la demande. Le [compacteur](../../agent_core/memory/history_compactor.py#L22) garde les tours entiers les plus récents, dont le dernier même s’il dépasse le budget souple. | Le modèle dispose à la fois de la note et d’une copie des échanges récents. Le seuil de contexte actif reste indicatif. |
| Ancien historique | Un dépassement crée une [archive](../../agent_core/context_assembler.py#L103) et peut ajouter un [outil de lecture](../../agent_core/tool_dispatch.py#L47). Le [constructeur du prompt](../../agent_core/prompt_builder.py#L67) n’alimente pas le paramètre facultatif `retrieved_blocks`. | Un fait peut rester sur disque et exiger une nouvelle décision de lecture du modèle pour redevenir visible. |
| Fin du tour | La [réponse finale](../../agent_core/orchestrator.py#L525) et les actions alimentent le journal. Le moteur [appelle ensuite le modèle mémoire](../../agent_core/orchestrator.py#L361) avant de rendre le résultat. | Ce temps s’ajoute à la latence et prolonge la détention du verrou du fil. |
| Continuité | Le [synthétiseur](../../agent_core/memory/committer.py#L136) reçoit la note précédente et le tour courant. Il produit un résumé conservé et une nouvelle note. La [vue de session](../../agent_core/memory/journal.py#L511) prend la dernière note valide. | L’historique complet n’est pas résumé à chaque tour. La stabilité des faits dépend de la qualité de chaque réécriture. |
| Échec de synthèse | Le [secours déterministe](../../agent_core/memory/journal.py#L593) conserve l’objectif, les actions et une portion de la note précédente. | La réponse reste disponible. La note est marquée dégradée et des éléments anciens peuvent disparaître du contexte courant. |

Cette analyse concerne principalement `ConversationAgent` et `AgentOrchestrator`. Les tâches de `AgentRunService` utilisent leurs points de reprise et une [continuation explicite](../../agent_core/structured_tasks.py#L692). Elles ne paient pas automatiquement cette synthèse conversationnelle. Les optimisations SQLite et JSON des tâches structurées ne couvrent pas le fichier de session conversationnelle.

## 2. Essais avec GPT‑5.5 réel

Le service Azure a déclaré `gpt-5.5-2026-04-24`. Dialogue synthétique en français, acteur en mode direct avec effort `low`. Pour les deux essais avec synthèse, le modèle mémoire est également GPT‑5.5. Le [synthétiseur](../../agent_core/structured_synthesizer.py#L80) demande un objet JSON sans imposer l’effort de raisonnement de l’acteur.

L’utilisateur donne une référence, 24 participants et 6 places par table, puis corrige le nombre de participants à 32. Après une question indépendante, il demande la référence et le nombre minimal de tables. L’oracle externe au modèle attend successivement `OK`, `OK`, `25` et `BERYL-391|6`. Le moteur repart d’un fil vide à chaque variante. Le contrôle final exige de retrouver une information ancienne, respecter la correction et effectuer le calcul.

| Variante | Tours vérifiés | Requêtes physiques | Jetons acteur | Jetons mémoire | Temps cumulé de synthèse | Temps des 4 tours |
|---|---:|---:|---:|---:|---:|---:|
| Seuil actif 16 000, synthèse GPT‑5.5 | 4/4 | 8 | 1 397 | 4 646 | 15,44 s | 20,74 s |
| Seuil actif 256, synthèse GPT‑5.5 | 4/4 | 8 | 2 708 | 4 493 | 12,25 s | 17,34 s |
| Seuil actif 16 000, secours local forcé | 4/4 | 4 | 1 477 | 0 | 0 s | 5,69 s |

**Le coût de la continuité est élevé sur ces échanges courts.** Avec synthèse, 9 139 des 13 244 jetons correspondent à `turn_memory`. Ces huit appels ont duré 27,687 s sur 38,080 s. Les 959 jetons de raisonnement déclarés pour la mémoire sont inclus dans la sortie. Les trois variantes totalisent 20 requêtes, 14 721 jetons déclarés et 12 validations positives. Aucun jeton en cache n’a été déclaré.

**Une petite fenêtre peut coûter davantage.** Au troisième tour, la variante 256 déclenche l’archivage. L’entrée de l’acteur passe à 1 022 jetons contre 364 sur la variante 16 000. L’archive, son pointeur et le schéma de lecture expliquent une partie de cet écart. `max_active_context_tokens` ne représente pas un plafond de la requête complète. Une [LLMContextPolicy](../../agent_core/context_planner.py#L220) peut contrôler l’admission de celle-ci sur estimation, avec une réserve de sortie et une marge.

**Le contrôle de secours réduit le total observé de 75,6 % des jetons et 72,6 % du temps** face au premier essai. La limitation à une requête physique par tour empêche la synthèse. La note de secours passe de 194 à 947 caractères et reste marquée dégradée. Le texte brut suffit ici à retrouver l’information. Ne pas déployer cette limite pour économiser la mémoire, car elle interdirait aussi une deuxième étape de l’acteur après un outil.

Il s’agit d’un seul dialogue par configuration dans un ordre fixe, sans outil métier et sans répétitions indépendantes. Les deux premiers tours vérifient un accusé de réception. Seul le dernier teste le rappel composé. Les temps incluent le réseau et varient avec le service. Les jetons sont les usages du fournisseur, sans extrapolation tarifaire. Ces données motivent un essai de synthèse sélective, sans établir son gain en production.

## 3. Fiabilité des souvenirs

### Une réponse rejetée peut influencer le tour suivant

Deux exécutions isolées proposent la même salle fictive `LILAC-49`. Dans la première, le validateur accepte. Dans la seconde, il rejette sans réparation. Le résultat public les distingue correctement. **Les deux objets JSON envoyés au synthétiseur sont identiques**, y compris `kind="final_response"` et `confidence=1.0`. La [dérivation](../../agent_core/memory/derivation.py#L103) utilise cette valeur fixe pour l’événement. Elle ne représente donc pas une probabilité de validité métier.

La sonde utilise volontairement un synthétiseur simulé qui transforme la proposition en réservation. La salle apparaît ensuite deux fois dans les deux prompts, dans la note et dans la réponse brute. Cela démontre la perte du signal de rejet à la frontière mémoire. La fréquence d’une telle erreur avec un modèle réel n’a pas été mesurée. Le [rendu](../../agent_core/memory/context_block.py#L126) invite déjà le modèle à contrôler les affirmations dérivées.

### Une contrainte peut rester enregistrée mais sortir du prompt

Sur six tours simulés avec un seuil actif de 512, une clé fictive est donnée au premier tour. Lorsque le synthétiseur omet silencieusement la clé au deuxième tour, elle est absente du prompt initial du troisième tour. La note reste marquée valide. En cas d’échec explicite de la synthèse ou de budget insuffisant après le premier tour, la clé reste visible jusqu’au quatrième tour et disparaît au cinquième. La demande initiale est toujours lisible dans le journal et une référence d’archive demeure disponible.

Ce test mesure la présence avant une lecture supplémentaire. Il ne prouve pas une perte définitive de données. Le secours conserve au plus une portion de la note antérieure, généralement un tiers du plafond, après les sections courantes. Une chaîne de secours successifs peut donc effacer des contraintes toujours utiles.

## 4. Fils longs et stockage

Quatre fils synthétiques de 100 tours sans outils, dans l’ordre 16 000, 2 048, 2 048, 16 000. Fournisseurs locaux déterministes, notes de longueur stable, moteur natif. Le banc compte les lectures et écritures du stockage de session et mesure le temps de `execute_turn`. Les valeurs ci-dessous sont données par fil de 100 tours. Les deux répétitions produisent les mêmes volumes à chaque seuil.

| Mesure par fil | Seuil 16 000 | Seuil 2 048 |
|---|---:|---:|
| Entrées de l’acteur, jetons estimés cumulés | 976 080 | 251 862 |
| Entrées de la mémoire, jetons estimés cumulés | 131 064 | 131 064 |
| Tours bruts au dernier appel | 74 | 8 |
| Première création d’archive | Tour 76 | Tour 10 |
| Contenu des archives écrit, cumulé | 0,26 Mo | 3,34 Mo |
| Traces JSON écrites | 5,76 Mo | 1,51 Mo |
| Chargements et sauvegardes de session | 400 et 300 | 400 et 300 |
| Fichier final de session | 399 384 octets | 399 384 octets |
| Volume cumulé des écritures de session | 60,20 Mo | 60,20 Mo |
| Durée locale des deux répétitions | 11,66 et 11,44 s | 13,40 et 12,83 s |

L’[estimateur](../../agent_core/context_planner.py#L489) compte environ quatre caractères sérialisés par jeton. Ces nombres servent à comparer les entrées, sans correspondance garantie avec la facturation. La petite fenêtre réduit de **74,2 %** l’entrée estimée de l’acteur et de **65,4 %** les deux entrées réunies. Elle multiplie par **12,9** le contenu des archives créées. Une nouvelle archive reprend le préfixe précédent qui s’allonge. La déduplication par empreinte du document complet ne supprime pas cette répétition. Les volumes mesurent les fichiers ou contenus logiques et excluent le trafic physique du disque.

Avec le seuil 16 000, les durées médianes par tour passent de **75,7 ms** sur les dix premiers tours à **155,7 ms** sur les dix derniers. La sauvegarde seule passe de 12,8 à 37,9 ms. Le [stockage](../../agent_core/session_repo.py#L213) recharge l’état pour comparer sa révision avant chaque remplacement atomique. Le [gestionnaire](../../agent_core/session_manager.py#L497) conserve des copies pour annuler une opération en échec. La [compaction](../../agent_core/session_manager.py#L434) écrit aussi les identifiants de blocs. Au total, l’équivalent de 151 fois la taille finale de session est écrit en 100 tours. Le dernier tour écrit environ 1,19 Mo.

La réconciliation seule, sans modèle, sans lecture disque et sans entrée manquante, a pris en médiane 1,30 ms à 100 tours, 13,07 ms à 500, 41,68 ms à 1 000 et 155,52 ms à 2 000. Cinq mesures sur chaque état synthétique déjà chargé. Les [boucles imbriquées](../../agent_core/session_manager.py#L356) recherchent pour chaque tour ses blocs, sa réponse et son entrée de journal. Elles justifient un index et un curseur de reprise.

## 5. Chantiers recommandés

| Ordre | Modification proposée | Test de décision |
|---|---|---|
| **P0.1** | Transmettre le verdict du validateur à l’événement final, au synthétiseur et à l’historique rejoué. Conserver l’identifiant du candidat, la version de règle, les preuves et la révision de la source. Une réponse rejetée reste une tentative identifiée. | Rejouer le même texte accepté puis rejeté. Les entrées mémoire diffèrent. Aucune valeur rejetée ne doit devenir un fait actif, y compris après reprise. |
| **P0.2** | Conserver hors prose les contraintes explicites de l’utilisateur, corrections, faits confirmés et tâches ouvertes. Identifier la source, la date de validité et la valeur remplacée. Une omission du modèle ne supprime pas une contrainte active. | Après 5, 25 et 100 tours, la correction 32 remplace 24. Tester aussi le changement de sujet, la révocation, une panne mémoire et deux fils portant la même référence. |
| **P1.1** | Choisir le traitement par tour. Accusé de réception sans changement durable, aucun appel mémoire. Correction explicite, mise à jour locale versionnée. Décision complexe ou conflit, synthèse bornée. Éviter la double inclusion de la réponse déjà fournie dans `assistant_outcome` et dans le résumé final, observée sur les 400 tours. | Comparer coût par tâche vérifiée, latence p50/p95 et rappel des corrections avec la politique actuelle. Distinguer une synthèse volontairement évitée d’un secours dégradé. |
| **P1.2** | Alimenter `retrieved_blocks` avec quelques éléments pertinents. Filtrer d’abord par projet, fil, portée, révision et statut actif. Commencer par les identifiants exacts et la recherche textuelle. Tester une recherche sémantique seulement pour les reformulations qui échappent à ce filtre. | Mesurer rappel des sources attendues, faits périmés rappelés, appels d’outil répétés et jetons après ajout du lecteur d’archives. Vérifier qu’aucun autre projet ne fournit de contexte par défaut. |
| **P1.3** | Écrire les événements de session par ajout, avec instantané périodique et index par tour. Conserver les contrôles de révision et une transaction durable avant de rendre la réponse. Stocker les archives par segments immuables avec un manifeste. | Rejouer 100 et 2 000 tours, simuler une interruption à chaque étape et comparer intégralement les états reconstruits. Suivre octets écrits, p95 et temps de réconciliation. |
| **P2** | Après validation de la fiabilité, expérimenter la synthèse différée. Valider immédiatement les événements et les corrections. Appliquer le résumé tardif uniquement si sa génération est encore courante. Borner séparément les jetons et le temps de la mémoire dans le budget global. | Lancer deux tours rapprochés avec un retard volontaire de synthèse. Aucun ancien résumé ne doit écraser une correction récente. Comparer aussi un modèle mémoire distinct à qualité mesurée. |

**Commencer par P0.1 et P0.2.** Le critère principal est la réussite vérifiée du dernier acte de chaque scénario. Pour mesurer l’effet d’une modification, rejouer les mêmes scénarios sur chaque variante, en alternant leur ordre et en conservant le même modèle acteur, les mêmes outils et les mêmes budgets. Compter dans les coûts les échecs et les reprises. Distinguer les réponses de confirmation des décisions qui dépendent réellement du passé.

## Reproduction et limites

Les [sondes](memoire.py) utilisent exclusivement des données synthétiques. Les [mesures](memoire-mesures.json) réunissent quatre séries locales, les contrôles de fiabilité, la réconciliation et les douze tours Azure. Les sondes ne modifient pas le moteur. Les 101 tests ciblés de mémoire, session, contexte, budget, comptabilité, cycle de conversation et récupération d’artefacts ont réussi.

Depuis la racine du dépôt, avec les dépendances de développement installées, exécuter les contrôles locaux avec ces commandes.

```powershell
python -m docs.performance_agentique.memoire --json artifacts/memoire-locale.json
python -m pytest -m "not live_llm" tests/test_incremental_memory.py tests/test_session_repo.py tests/test_context_planner.py tests/test_context_projection.py tests/test_runtime_accounting.py tests/test_llm_budget.py tests/test_conversation_lifecycle.py tests/test_artifact_read_recovery.py
```

Les deux commandes facultatives suivantes sont payantes. Elles utilisent le déploiement Azure `gpt-5.5` et les paramètres Azure OpenAI fournis au processus. Le premier mode autorise au plus vingt requêtes, le second quatre. Les exécutions observées ont utilisé respectivement seize et quatre requêtes. Les scripts ne consignent ni la clé, ni l’adresse de la ressource, ni le texte généré.

```powershell
python -m docs.performance_agentique.memoire --live --json artifacts/memoire-azure.json
python -m docs.performance_agentique.memoire --fallback-live --json artifacts/memoire-secours.json
```

Mesures effectuées avec Python 3.12.16 disponible sur l’hôte et les dépendances du venv local dont le lanceur ne fonctionne pas. Les fenêtres 256 et 2 048 servent à provoquer la compaction. Aucun seuil universel n’est déduit de ces valeurs.
