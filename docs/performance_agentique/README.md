# Performance agentique d’agent-core 0.7.0

> Cet audit décrit l’état initial au commit `f52ca37`. Les [quatre chantiers réalisés et les essais GPT‑5.5](implementations.md) sont documentés séparément.

Les travaux sur la mémoire couvrent les [conversations](memoire-implementation.md) et les [tâches structurées autonomes](memoire-taches.md).

Le [bilan des améliorations P1 et P2](resolution-apres.md) compare les deux parcours avec le même validateur, sur Azure et hors ligne.

**Audit du 12 décembre 2026** · Windows · Python 3.12.16 · `main` · `f52ca373dcab1cca3c0100cf583730f567da6165` · version alpha

## Décision pour les projets IA

**Je garderais agent-core comme moteur commun pour les tâches à outils qui exigent des preuves, une reprise ou un résultat contrôlable.** Je choisirais par défaut `AgentRunService` avec une tâche structurée native, un budget explicite et un validateur propre au projet. Pour un dialogue court, `ConversationAgent` en mode `direct` suffit comme référence. Le gain de qualité de la supervision systématique reste à démontrer.

Quatre observations déterminent ce choix.

1. **Fiabilité.** Les 508 tests hors ligne passent. La version 0.7.0 retrouve les 20 succès et les 4 résultats partiels de 24 trajectoires GPT‑5.5 rejouées. Elle distingue correctement ces deux issues avec le validateur de l’expérience.
2. **Qualité.** Sur huit tâches synthétiques historiques, la refonte a gagné un succès sur 24 par rapport à une boucle minimale et aucun par rapport à la version précédente. Ces données ne suffisent pas à prédire la qualité d’un autre projet.
3. **Coût.** Sur quatre lectures indépendantes simulées, la tâche simple utilise 5 appels de modèle, la supervision par défaut 7 et la réflexion systématique 11. Sur douze lectures, grouper les demandes fait passer le nombre d’appels de 13 à 2.
4. **Débit.** Avec le stockage local partagé et un modèle instantané, huit travailleurs plafonnent à environ 3,9 tâches/s, comme un seul. Séparer les stockages par projet améliore le débit de 29 % à quatre travailleurs dans cette expérience.

**La première amélioration de qualité est applicative.** Un projet doit définir ce qui prouve la réussite. Un résultat livré, un JSON conforme ou une critique favorable sont trois signaux insuffisants à eux seuls. La première amélioration de vitesse à essayer est de grouper les lectures indépendantes. La première optimisation interne à mesurer concerne les transactions du journal.

[Mesures et métadonnées](mesures.json) · [Banc de mesure des tâches](../../examples/benchmark_scaling.py) · [Concurrence](concurrence.py) · [Sondes de comportement](sondes.py)

## 1. Périmètre et solidité des résultats

| Source | Volume et méthode | Ce qu’elle permet de conclure |
|---|---|---|
| Code et tests de la 0.7.0 | 508 tests réussis, 28 tests `live_llm` exclus. Ruff conforme et mypy conforme sur 69 fichiers du cœur. | Les contrats testés passent dans cet environnement. |
| Exemple consommateur | 2 tests de `agent-core-exemple` et 2 contre-exemples contrôlés | Le consommateur fonctionne avec la version locale. Sa validation laisse des cas vides. |
| Test comparatif fourni | 2 valeurs × 2 répétitions × 3 variantes, 12/12 conformes | Le dispositif d’évaluation exécute, apparie et note les essais. |
| Mesures ajoutées | 45 exécutions structurées et 120 exécutions concurrentes, toutes validées sur des données synthétiques | On peut isoler les appels, les écritures, la latence locale et le débit, sans inférence distante. |
| Archives Azure des 28 et 29 novembre | 72 + 184 essais, 777 requêtes avec usage, 12 identités de tâche distinctes | On observe la qualité et les coûts historiques sur des modèles et scénarios précis. Les répétitions ne créent pas 256 tâches indépendantes. |
| Rejeu sur la 0.7.0 | 24 trajectoires historiques, 108 appels d’outil reproduits | Le moteur traite les mêmes décisions et retrouve les mêmes verdicts. La capacité du modèle à refaire ces choix aujourd’hui demeure inconnue. |

La couverture globale de **85,99 %** associe 9 439/10 538 lignes exécutables (89,57 %) et 2 280/3 090 branches (73,79 %). Le dépôt fixe son seuil à 75 % sur la mesure combinée. La couverture reste plus faible dans `investigation_state.py` (67 %) et `structured_synthesizer.py` (72 %). Ces pourcentages renseignent sur les chemins testés, sans mesurer la justesse des réponses.

L’audit antérieur du répertoire porte sur `637b92b` (0.6.0). La [migration documentée](../model-led-runtime-refactoring.md) et les tests actuels confirment les changements de sémantique de réussite, de conservation de l’objectif, de limitation des outils, de progression et de reprise. Les essais Azure comparatifs portent sur `aae23f8` et `637b92b`. Dix fichiers du cœur diffèrent entre `aae23f8` et la version auditée, dont l’adaptateur Azure et le traitement des tâches structurées.

Je n’ai lancé aucun appel de modèle payant. Je n’ai modifié ni la bibliothèque ni les projets consommateurs. L’analyse se limite aux usages génériques et aux applications non offensives identifiables localement. Les projets de cybersécurité offensive sont exclus, de même que toute extrapolation à des applications distantes sans code ou traces accessibles.

## 2. Quel mode utiliser selon le projet

| Besoin | Point de départ conseillé | Vérification qui décide du succès |
|---|---|---|
| Dialogue bref, rédaction, reformulation | `ConversationAgent` + `RunOptions.direct()` si la mémoire est utile. Pour un seul texte sans état, mesurer aussi un appel simple. | Respect des contraintes, fidélité des faits, appréciation humaine sur des exemples masqués. |
| Extraction, classification, calcul ou rapprochement de données | `AgentRunService` + `StructuredTaskSpec`, contrat JSON pour une interface machine | Exactitude par champ et par enregistrement, contrôle des unités et des totaux par code, gestion explicite des données absentes. |
| Recherche documentaire avec sources | Tâche structurée, preuves et relecture d’artefacts. Tester `investigation=True` pour les dossiers contradictoires. | Retrouver les passages exigés, vérifier que chaque affirmation est étayée et que les contradictions sont signalées. |
| Assistant de développement sur dépôts applicatifs | Tâche structurée avec lectures groupées lorsque les fichiers sont connus | Tests indépendants, résultat reproductible, références de fichier et de ligne générées par l’outil. |
| Dialogue long, clarification ou collecte progressive | `investigate` si la décision de poursuivre ou de demander une précision est utile | Rappel des consignes anciennes, contradictions, nombre de questions réellement nécessaires et succès après reprise. |
| Traitement différé et outils externes à effets persistants | Service structuré, identifiant stable par opération, reprise de `pending` et rapprochement des résultats ambigus | Résultat externe confirmé, aucune opération répétée, coût et temps cumulés jusqu’à validation. |
| Nombreux projets simultanés | Espaces de noms distincts, stockage par projet à tester, mesure de la file d’attente | Débit de succès vérifiés, latence en charge et absence de mélange de sessions. |

### Applications locales

**agent-core-exemple.** C’est le consommateur Python directement testé. Les scénarios nominaux de lecture et de poésie passent en deux appels en texte et trois en JSON. En substituant un fournisseur qui n’appelle aucun outil, le programme affiche aussi `OK` ou `{"poem":""}`. Dans les deux cas, `completed`, `ok=True`, `verified=False`, `unverified_result` et zéro lecture. Le schéma exige une chaîne, et `poem_agent/app.py` se fie à `ok`.

Pour ce projet, vérifier une lecture réussie de `theme.txt` dans le bon espace, le contenu non vide après nettoyage et les contraintes de longueur. Contrôler à part l’adhérence au thème et la qualité littéraire. Si le thème est toujours connu, comparer à une lecture faite directement par l’application avant la génération. Épingler une version testée du cœur, car `pyproject.toml` référence actuellement `main`.

**Application de vision en C++.** Le README décrit un moteur C++, des analyses et de la vision. Aucune intégration directe à agent-core n’a été repérée dans les fichiers applicatifs examinés. Pour une future fonction de compte rendu hors ligne, laisser les calculs au moteur et comparer les chiffres cités aux sorties figées. Mesurer séparément la qualité de l’extraction visuelle, celle du calcul et celle de la synthèse. Aucune performance de cette application n’a été mesurée.

**Pilote sans modèle de langage.** Le README et le document d’architecture excluent le LLM du pilote actuel. Garder ce périmètre. Aucun bénéfice de l’intégration n’est établi. Une éventuelle étude descriptive séparée utiliserait des données fictives et des contrôles de fidélité aux sources. Aucun traitement métier de cette application n’a été exécuté.

Pour les autres usages, les lignes du tableau sont des profils à expérimenter. Les tests de poésie et de calcul synthétique ne valident pas la qualité métier d’un nouveau produit.

## 3. Ce que montrent les essais avec modèles réels

### Comparaison historique à budget commun

GPT‑5.5 `gpt-5.5-2026-04-24`, effort demandé `low`, 8 tâches × 3 répétitions. Chaque variante dispose des mêmes deux outils de lecture, de 7 requêtes physiques, 8 tentatives d’outil, 2 200 jetons de sortie par requête, 24 000 jetons comptabilisés au total et 300 secondes. Le protocole commun masque les lecteurs internes. Les deux moteurs structurés n’utilisent ni supervision ni réparation. Le correcteur compare l’objet JSON à la réponse attendue, types compris.

| Variante | Succès exacts | Tâches réussies 3 fois sur 3 | Durée médiane | Jetons d’entrée cumulés | Coût estimé par succès |
|---|---:|---:|---:|---:|---:|
| Refonte `aae23f8` | 20/24 (83,3 %) | 6/8 | 11,65 s | 66 252 | 0,0516 USD |
| Prédécesseur `637b92b` | 20/24 (83,3 %) | 6/8 | 11,56 s | 67 457 | 0,0551 USD |
| Boucle minimale historique | 19/24 (79,2 %) | 5/8 | 10,31 s | 45 913 | 0,0488 USD |

La refonte et le prédécesseur gagnent chacun une paire où l’autre échoue. L’écart moyen de 0 point a un intervalle historique à 95 % de −12,5 à +12,5 points. Face à la boucle minimale, la refonte gagne deux paires et en perd une, soit +4,2 points, intervalle de 0 à +12,5 points. Le bootstrap rééchantillonne les huit identités de tâche sur 10 000 tirages. Avec si peu de tâches et de désaccords, aucune supériorité générale n’est établie.

Face à la boucle minimale, la refonte consomme **44,3 % de jetons d’entrée supplémentaires**, pour les mêmes 72 requêtes et 108 actions d’outil par variante. Sa durée médiane est supérieure de 13,0 % et son coût par succès de 5,7 %. Face au prédécesseur, le coût par succès baisse de 6,5 % dans cet échantillon. Le coût inclut les échecs au numérateur. Les tarifs et l’usage proviennent des archives, sans vérification de facture ni actualisation tarifaire. La boucle minimale historique est distincte du bras `minimal` du test hors ligne fourni.

### Pourquoi les réponses échouent

- Sur la refonte, les six tâches de rapprochement, planification, tournée et diagnostic d’événements totalisent **18/18**. Les deux tâches de code totalisent **2/6**. Les échantillons par catégorie sont trop petits pour classer les compétences du modèle.
- Pour `revision-rollup-diagnosis`, les **9 réponses des 3 variantes** citent la ligne 7 au lieu de 8. La ligne 7 contient `continue`. Le filtre erroné est ligne 8, en comptant la ligne vide. Le correctif et les deux calculs sont justes. Toutes les lignes utiles ont été lues. Fournir directement les numéros physiques et vérifier la référence avec un outil est une expérience prioritaire. Le score strict reste inchangé.
- L’autre erreur de la refonte concerne le champ `actual` de `transfer-quota-diagnosis`. Utiliser une exécution de référence pour vérifier le calcul avant la réponse finale.
- Les 1 162 actions de lecture ou d’inventaire des 256 essais sont marquées `ok`. Les échecs portent sur la sortie, le raisonnement ou la capacité disponible. Ce corpus évalue peu la sélection d’outils en situation difficile et la reprise après défaillance.

### Modèle, effort et plafond de sortie

| Groupe, plafond par requête | Modèle | Succès low → high | Médiane low → high | USD estimés par succès low → high |
|---|---|---|---|---|
| Initial, 2 200 | GPT‑5.5 | 20/24 → 19/24 | 11,6 → 17,5 s | 0,052 → 0,084 |
| Initial, 2 200 | DeepSeek V4 Pro | 0/24 → 0/24 | 15,7 → 15,6 s | indéfini → indéfini |
| 4 tâches supplémentaires, 6 000 | GPT‑5.5 | 8/8 → 8/8 | 11,1 → 14,8 s | 0,041 → 0,063 |
| 4 tâches supplémentaires, 6 000 | DeepSeek V4 Pro | 4/8 → 6/8 | 18,6 → 26,5 s | 0,038 → 0,035 |
| Diagnostic sur 4 tâches initiales, 6 000 | GPT‑5.5 | 5/8 → 8/8 | 11,5 → 18,5 s | 0,066 → 0,067 |
| Diagnostic sur 4 tâches initiales, 6 000 | DeepSeek V4 Pro | 1/8 → 4/8 | 34,0 → 31,0 s | 0,198 → 0,050 |

Ces lignes couvrent uniquement le bras refactorisé. Sur le groupe initial, les cinq échecs de GPT‑5.5 `high` et les 48 de DeepSeek sont des troncatures. Sur les **mêmes huit essais diagnostiques** à effort élevé, passer de 2 200 à 6 000 donne 0/8 → 4/8 pour DeepSeek et 8/8 → 8/8 pour GPT‑5.5. Le diagnostic a été ajouté après observation des premières troncatures. Les tâches supplémentaires sont différentes, et ne permettent pas d’isoler l’effet du plafond.

**Choix initial à tester.** Parmi ces configurations, GPT‑5.5 `low` est une bonne référence pour les tâches courtes. Tester un effort supérieur sur les classes qui échouent au contrôle métier, avec une place suffisante pour la réponse. Pour DeepSeek, calibrer le plafond sur les troncatures par classe. Sur un autre exemple historique très court de stock, les deux modèles ont réussi en trois requêtes avec 2 000 jetons par réponse à `07fb4e3`. Un échec à 2 200 sur des tâches complexes ne condamne pas le modèle sur les tâches courtes.

Les données DeepSeek donnent un nom de déploiement et 66 requêtes dont les jetons de raisonnement déclarés dépassent la sortie. Conserver cette anomalie dans les tableaux de bord et éviter d’ajouter ces jetons au total de sortie. L’effort consigné est demandé, la latence est indicative et certains groupes ont tourné en parallèle. Le score de la refonte réutilise le même correcteur pour l’acceptation interne et l’évaluation externe. Leur concordance est attendue et ne prouve pas qu’un validateur métier inconnu sera fiable.

## 4. Coût local de l’orchestration en 0.7.0

### Une somme de nombres lus par outil

Un fournisseur déterministe demande les cellules puis calcule leur somme à partir des réponses visibles. Le validateur compare le total à celui de la source, contrôle l’ordre exact des lectures et le nombre d’identifiants de preuve. Cinq répétitions par configuration, dans un ordre aléatoire par bloc, avec les mêmes valeurs à taille égale. Les 45 exécutions ont passé ces contrôles. Les valeurs sont des médianes.

| Configuration | Appels de modèle | Durée locale | Caractères présentés au modèle | Écritures de l’état | Volume JSON cumulé | Ajouts au journal |
|---|---:|---:|---:|---:|---:|---:|
| 1 lecture | 2 | 280 ms | 2 516 | 12 | 102 ko | 25 |
| 4 lectures | 5 | 733 ms | 9 605 | 27 | 398 ko | 64 |
| 4 avec contrat JSON | 6 | 768 ms | 17 480 | 29 | 470 ko | 69 |
| 4 avec LangGraph | 5 | 727 ms | 9 605 | 27 | 399 ko | 64 |
| 4 supervisées, réflexion sur stagnation | 7 | 912 ms | 16 430 | 38 | 641 ko | 81 |
| 4 supervisées, réflexion à chaque lot | 11 | 1 108 ms | 31 530 | 46 | 854 ko | 101 |
| 12 séquentielles | 13 | 1 906 ms | 47 970 | 67 | 2 042 ko | 168 |
| 12 demandées ensemble | 2 | 1 220 ms | 7 380 | 34 | 1 006 ko | 102 |
| 24 séquentielles | 25 | 3 834 ms | 158 550 | 127 | 6 840 ko | 324 |

Le chronomètre entoure `service.execute`, stockage et validation compris. Il exclut la construction du service, la compilation initiale du graphe, la création initiale des tables, le réseau et toute inférence. Les caractères additionnent uniquement les contenus des messages, sans les schémas ni les enveloppes du fournisseur. Les ko sont décimaux et comptent les tailles successives de `state.json`, hors artefacts et SQLite. Ils ne décrivent ni le trafic physique du disque ni le stockage final. Chaque essai utilise une racine neuve et un budget de 32 appels, 24 tentatives d’outil et 30 itérations. Les durées varient avec la charge locale. Les cinq mesures à 24 lectures vont de 3,81 à 4,71 s.

**Réduire les allers-retours.** Le lot de douze économise 11 appels, 84,6 % des caractères et 36,0 % du temps local. Les outils restent exécutés séquentiellement dans [la boucle de traitement](../../agent_core/structured_tasks.py#L1022). Le gain vient des échanges évités. Grouper seulement les lectures indépendantes dont on connaît déjà les paramètres. Conserver un enchaînement lorsque l’action suivante dépend du premier résultat.

**Payer la supervision quand elle change le résultat.** Sur quatre lectures, le mode supervisé ajoute le plan et la critique, soit +40 % d’appels et +24 % de temps local. Une réflexion après chaque lot fait monter le total à 11 appels et triple le volume de texte. Le [code](../../agent_core/structured_investigation.py#L81) déclenche par défaut une réflexion lorsque le compteur de stagnation atteint trois. La présentation du README qui décrit une révision après chaque lot correspond à `every_batch`. Aucun essai Azure comparatif disponible ici ne chiffre le bénéfice de cette supervision.

**Distinguer format et résultat.** Dans le scénario avec outils, le contrat JSON ajoute une finalisation sans outil. Garder cet appel si le consommateur attend des champs typés. Valider ensuite les valeurs et réserver la capacité nécessaire aux corrections. Les 727 et 733 ms observées pour LangGraph et le noyau natif sont trop proches pour départager les noyaux. Choisir le graphe pour un besoin d’intégration explicite.

### Où part le temps

À 24 lectures, l’état final pèse 138 ko, alors que le cumul atteint **6,84 Mo**, soit 49,6 fois la taille finale. De 12 à 24 lectures, la durée double, le volume d’état réécrit est multiplié par 3,35 et le texte cumulé par 3,31. Ce profil est compatible avec la réécriture répétée d’un historique croissant. Quatre tailles ne suffisent pas à établir une loi générale.

Sur cette même série, la médiane des parts individuelles est de **73,2 %** dans `SqliteExecutionJournal.append` et de **88,1 %** en ajoutant `JsonFileRunStore._atomic_write`. On mesure les durées des méthodes, y compris les opérations Python et l’attente du système. La part de l’inférence distante dans une application réelle reste inconnue.

- [Journal SQLite](../../agent_core/execution_journal.py#L80). Chaque ajout ouvre une connexion, démarre une transaction d’écriture et alloue un numéro de séquence. Comparer la réutilisation de connexions par travailleur et le regroupement des événements purement descriptifs entre deux étapes durables.
- [Sauvegarde des points de reprise](../../agent_core/run_service.py#L462) et [écriture JSON](../../agent_core/run_store.py#L112). Chaque sauvegarde sérialise l’état complet, synchronise le fichier puis le remplace. Mesurer un format compact, puis des changements incrémentaux avec instantanés périodiques si le volume le justifie.
- Conserver les écritures nécessaires avant un effet externe, après son résultat, lors d’une mise en attente et à la clôture. Rejouer les tests d’interruption à chaque étape avant de retenir une optimisation.
- Pour les services de longue durée, suivre la taille du [registre des verrous](../../agent_core/run_store.py#L133). Le dictionnaire global conserve un verrou par chemin rencontré. Sa croissance est visible dans le code. L’impact mémoire en production reste à mesurer.

### Plusieurs projets simultanés

Chaque bloc soumet huit tâches. Chaque tâche lit un nombre et réalise deux appels simulés. Un service et un espace de noms par projet, un identifiant par tâche. Trois blocs par configuration, ordre mélangé, 120/120 succès vérifiés. Le débit est la médiane des débits des blocs. La latence est mesurée par tâche une fois démarrée dans un thread, hors file d’attente. Le p95 utilise le 23ᵉ temps trié sur 24, donc reste indicatif.

| Travailleurs | Racines de stockage | Débit médian | Latence médiane | p95 observé |
|---:|---|---:|---:|---:|
| 1 | commune | 3,90/s | 255 ms | 270 ms |
| 2 | commune | 3,93/s | 457 ms | 678 ms |
| 4 | commune | 3,80/s | 830 ms | 1 847 ms |
| 8 | commune | 3,88/s | 1 414 ms | 2 061 ms |
| 4 | une par projet | 4,89/s | 808 ms | 868 ms |

**À quatre travailleurs, le stockage séparé améliore le débit de 28,8 % et réduit le p95 observé de 53 %.** Les trois blocs séparés dépassent chacun les trois blocs partagés. La séparation change à la fois la base, les répertoires d’état et les artefacts. On ne peut pas attribuer tout le gain à SQLite. Le test porte sur un seul processus Windows, sans réseau, sans attente d’outil et sans saturation d’un fournisseur. Refaire la mesure sur l’hôte cible, avec la file d’attente et les quotas effectifs.

## 5. Fiabilité des décisions et des mesures

### A. Le validateur définit la réussite

[AgentRunResult](../../agent_core/run_models.py#L151) expose le cycle de vie, le résultat métier et la cause d’arrêt. `ok` admet un candidat non vérifié. `verified` exige une acceptation déterministe ou externe liée au candidat et aux empreintes du texte et de la sortie structurée. Une évaluation déclarée de type `model` ne suffit pas. Le moteur fait confiance à la qualité de la fonction [AcceptancePolicy](../../agent_core/acceptance.py#L47).

**Contre-exemple reproduit.** Le fournisseur envoie des arguments invalides, puis devine la bonne valeur 42. Aucune lecture n’a lieu. La tentative crée tout de même une observation `invalid_arguments`. Un validateur qui vérifie la valeur et la présence d’un identifiant déclare `verified_success`. En exigeant également un statut `ok`, on obtient `partial_result`. C’est le cas à corriger en priorité dans les exemples qui se contentent de `candidate.evidence_ids`.

Pour une tâche factuelle, l’application doit retrouver l’observation attendue, contrôler outil, statut, paramètres ou empreinte, version de la source et périmètre, puis comparer la réponse à la donnée relue ou recalculée. En cas de preuve inaccessible, retourner `inconclusive`. Préférer un diagnostic précis et une réparation bornée pour une erreur corrigeable. Mesurer le succès initial et le gain net après réparation. La présence d’un document lisible à elle seule ne garantit pas la véracité de toutes les affirmations.

### B. La critique conversationnelle peut viser un autre texte

La sonde conversationnelle enregistre chaque appel dans le journal. Le scénario contient une seule action et, après celle-ci, la réflexion et la décision demandent de conclure.

| Mode | Appels observés | Déroulement |
|---|---:|---|
| `direct` | 3 | Deux appels pour l’action et la réponse, puis mémoire |
| `investigate` | 6 | Plan, action, réflexion, décision, rendu, mémoire |
| `deep_investigate` | 6 | Même chemin après la décision de conclure, sans appel de critique |
| `deep_investigate` avec brouillon immédiat | 5 | Plan, brouillon, critique, nouveau rendu, mémoire |

Ces nombres décrivent un chemin donné. Sur les deux noyaux, [la conclusion après outil](../../agent_core/investigation_controller.py#L838) peut aller au rendu sans passer par la critique demandée par le préréglage. Sur le chemin du brouillon, le critique approuve `first draft` et le rendu final renvoie `changed` avec `final_critique_approved`. Sans validateur, le résultat est correctement classé `unverified_result`. La [validation applicative](../../agent_core/investigation_controller.py#L1076) porte sur le texte rendu.

Si le contrat métier impose une relecture finale, enregistrer l’empreinte de la sortie effectivement relue et vérifier qu’elle correspond à la sortie livrée. Côté tâches structurées, la [critique](../../agent_core/structured_investigation.py#L194) est liée au candidat, mais sa vue est limitée aux 24 000 premiers caractères du brouillon et à des extraits de huit résultats récents. Un rapport long mérite des contrôles par section.

### C. Les coûts d’un fournisseur personnalisé peuvent disparaître

Un adaptateur de test conforme aux signatures retourne une `LLMCompletionResult` typée avec 10 jetons d’entrée et 2 de sortie par appel. Sans publication dans le collecteur, le journal compte **3 appels et 36 jetons** en direct, tandis que `result.to_dict()["usage"]` annonce **0 appel, 0 jeton et un relevé complet**. En investigation, l’écart est de 6 appels et 72 jetons. Avec `publish_llm_completion`, les compteurs concordent.

[ConversationAgent](../../agent_core/conversation.py#L170) collecte les publications. Une [liste vide](../../agent_core/llm/base.py#L294) satisfait le test de complétude. Les quatre adaptateurs intégrés publient leurs réponses. La [tâche structurée](../../agent_core/structured_tasks.py#L1504) construit ses propres enregistrements. Le risque concerne surtout l’ajout d’adaptateurs personnalisés et le suivi budgétaire transversal.

Centraliser l’enregistrement logique à une frontière commune, dédupliquer les publications, et signaler un usage inconnu quand le journal et le résumé divergent. Tester les deux points d’entrée avec et sans usage, en différenciant requêtes physiques, nouvelles tentatives, appels logiques et étapes de mémoire. En attendant, rapprocher les événements `model.completed` de la liste des appels avant de calculer les coûts.

### D. Reprise, identifiants et comparaison de versions

La réutilisation de `namespace_id` et `run_id` peut retourner directement un résultat déjà produit. Dans la sonde, un premier validateur accepte 42. Avec la même spécification et un nouveau validateur qui rejette tout, le même identifiant rend encore `verified_success` et le nouveau validateur n’est jamais appelé. Un nouvel identifiant donne `partial_result`. En conversation, changer `direct` en `deep_investigate` sans changer l’identifiant restitue aussi le résultat existant.

Ce comportement d’idempotence est utile après un incident. Il fausse une comparaison si deux expériences partagent une identité. [La spécification structurée](../../agent_core/structured_tasks.py#L296) contient les paramètres explicites, tandis que le validateur et certains réglages hérités vivent dans le service. Conserver l’identifiant pour une vraie reprise. Pour une nouvelle évaluation, versionner modèle effectif, consignes, outils, données, validateur et budget. Générer un identifiant distinct par variante et répétition. Lorsqu’une tâche a des effets externes, réévaluer les preuves conservées sans reproduire ces effets.

Le [service structuré](../../agent_core/run_service.py#L213) dispose de points de reprise, d’un état `pending` et d’une résolution des effets ambigus. Les [tests de reprise](../../tests/test_run_recovery.py) couvrent notamment la conservation des résultats, les reprises multiples et les propriétaires concurrents. Le chemin conversationnel sait reprendre un outil en attente. Une interruption arbitraire sans résultat peut encore demander une intervention de l’hôte. L’écriture atomique d’un fichier n’établit pas à elle seule une transaction avec une opération externe.

### E. Mémoire, contexte et recherche de preuves

- Le [compacteur](../../agent_core/memory/history_compactor.py#L14) conserve les tours récents en groupes entiers, y compris le dernier s’il dépasse l’enveloppe souple. Le [contexte de conversation](../../agent_core/context_assembler.py#L99) peut archiver le préfixe et transmettre une référence. Les tests de [projection](../../tests/test_context_projection.py) vérifient l’accès après éviction et la conservation de l’objectif. La capacité du modèle à décider spontanément de relire la bonne source reste à mesurer.
- La synthèse de mémoire coûte un appel supplémentaire sur les chemins observés. Les limites par défaut sont de 64 000 caractères d’entrée pour la synthèse, 6 000 pour la transmission au tour suivant et 4 000 pour le résumé. Les observations, hypothèses et propositions du modèle doivent conserver leur provenance. Mesurer le rappel après un changement de sujet et après une correction tardive.
- Le [registre de preuves](../../agent_core/evidence.py#L185) recherche des métadonnées et d’éventuels aperçus. Avec 45 observations et le terme recherché uniquement dans le premier contenu, la sonde obtient **0 puis 0** résultat sur deux pages avec les valeurs par défaut. Avec un aperçu de 32 octets, elle obtient **0 puis 1**. La première page vide conserve un curseur. Parcourir les pages et relire le corps de l’artefact lorsqu’une correspondance sur le contenu est nécessaire.
- La [politique d’artefacts](../../agent_core/tool_artifacts.py#L54) prévoit 64 Kio de contexte actif, un aperçu de 4 Kio, des lectures de 16 Kio au plus, 20 lectures et 256 Kio cumulés par exécution. Le registre dispose séparément de 40 consultations par défaut. L’accès à un artefact volumineux doit être ciblé. Tester des informations au début, au milieu et à la fin, ainsi que des références contradictoires.
- Les aperçus de preuve et les traces détaillées sont désactivés par défaut. Les points de reprise, sessions et artefacts peuvent encore contenir des données applicatives. Définir les durées de conservation pour chaque stockage. La purge du journal par espace de noms se limite au journal.

### F. Budgets et portabilité

Les [réglages](../../agent_core/settings.py#L42) donnent 16 000 jetons estimés de contexte conversationnel actif et 120 secondes de délai fournisseur. Les budgets globaux de modèle et de contexte restent optionnels. La tâche structurée borne par défaut à 6 itérations et 8 tentatives d’outil. Les [préréglages conversationnels](../../agent_core/run_options.py#L71) autorisent respectivement 10, 50 et 100 tentatives d’outil. Ces valeurs ne fixent pas un coût total.

1. Définir par famille de tâches les plafonds d’appels logiques, de requêtes physiques quand l’adaptateur les gère, de jetons et de temps écoulé. Réserver la finalisation, la validation et la mémoire. Une tentative refusée peut consommer une unité du budget d’outil. Suivre séparément les outils réellement exécutés.
2. Régler `LLMContextPolicy` d’après la fenêtre du déploiement, avec réserve de sortie et marge. L’[estimation locale](../../agent_core/context_planner.py#L489) divise la longueur sérialisée par quatre. Mesurer son écart aux jetons rapportés, en particulier pour le JSON et les langues utilisées.
3. Distinguer durée cumulée des appels et échéance de l’exécution. Le contrôle avant lancement ne peut pas interrompre un outil synchrone déjà en cours. Prévoir des délais applicatifs pour les outils lents et tester les reprises après expiration.
4. Utiliser les capacités annoncées par l’adaptateur et les paramètres effectivement envoyés. Le cœur fournit OpenAI, Azure OpenAI, Azure Anthropic et une variante LangChain pour Azure OpenAI. Les tests de [conformité](../../tests/test_provider_conformance.py) couvrent les nouvelles tentatives, les arrêts normalisés et les délais. Une équivalence de qualité entre fournisseurs reste à établir par projet.

## 6. Ordre de travail recommandé

| Priorité | Action | Critère de décision proposé |
|---|---|---|
| P0, applications | Définir une règle d’acceptation par tâche. Tester absence d’outil, observation échouée, mauvaise source, réponse vide, JSON valide mais faux. | Aucun succès vérifié sur ces contrôles négatifs. Pour les tâches subjectives, distinguer conformité mesurable et jugement humain. |
| P0, mesures | Rapprocher journal et résumé, enregistrer la version du validateur et isoler les identifiants des essais. | Aucun appel connu absent du décompte. Tout coût incomplet est marqué comme tel. |
| P1, qualité | Numéroter les sources, contrôler les calculs, comparer zéro et une réparation guidée. Mesurer la relecture du texte réellement livré. | Publier les tâches récupérées, les régressions et le coût supplémentaire par succès récupéré. |
| P1, vitesse | Grouper les lectures indépendantes. Comparer les racines de stockage communes et séparées, puis optimiser les transactions et les sauvegardes. | Amélioration du débit et du p95 sur la charge cible, mêmes verdicts et mêmes garanties de reprise. |
| P2, supervision | Comparer la tâche simple, la réflexion sur stagnation et la réflexion systématique. Ajouter un mode conversationnel seulement lorsqu’il répond au besoin. | Conserver la variante qui améliore les succès vérifiés à coût acceptable sur des tâches inédites. |

### Protocole commun pour décider projet par projet

**Je commencerais par un pilote de 30 tâches distinctes par famille et trois répétitions par variante**, à adapter au coût. C’est une proposition de départ. La précision statistique dépend du nombre de tâches indépendantes, de la fréquence des désaccords et du gain minimal qui justifie le changement.

- Geler les entrées, la version des outils, leurs réponses de référence, les contraintes, les critères et les plafonds avant l’essai. Réserver un jeu indépendant pour la décision finale. Inclure des cas où la bonne action est de demander une précision ou d’indiquer l’absence de preuve.
- Comparer d’abord le meilleur procédé déterministe disponible, une boucle minimale et la tâche structurée. Varier ensuite une seule dimension par expérience. Apparier par tâche et répétition, réinitialiser l’environnement et mélanger l’ordre des variantes. Comparer à budget identique puis aux budgets d’exploitation.
- Prévoir un correcteur indépendant de l’agent et, pour mesurer les faux succès du validateur, distinct de la règle d’acceptation en production. Pour la rédaction, masquer la variante aux évaluateurs humains. Mesurer la répétabilité, y compris la proportion de tâches réussies à chaque répétition.
- Publier **succès externes / toutes les tentatives**, **succès déclarés à tort / succès déclarés**, partiels, demandes de précision justifiées, troncatures, lectures répétées, rappel des preuves, réussite après interruption et interventions humaines. Conserver les échecs au dénominateur pertinent.
- Publier le coût cumulé des tentatives divisé par les succès externes, les p50 et p95 de bout en bout, le temps jusqu’à validation, les requêtes physiques et le débit de succès validés. Si aucun succès n’est observé, le coût par succès est indéfini. Rééchantillonner les tâches entières pour l’intervalle de confiance des écarts appariés.

Le [banc d’évaluation existant](../benchmark_readiness.md) offre déjà des tâches, variantes, correcteurs, budgets et comparaisons appariées. L’investissement prioritaire est de créer des cas représentatifs de chaque application et des correcteurs fiables.

## 7. Reproduction et traçabilité

Depuis la racine du dépôt, avec Python 3.12 et les dépendances de développement disponibles, ces commandes PowerShell utilisent uniquement des fournisseurs simulés. Le dossier temporaire de pytest doit être neuf.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:COVERAGE_FILE = "$PWD\artifacts\.coverage-agentic"
New-Item -ItemType Directory -Force artifacts | Out-Null
$env:TEMP = "$PWD\artifacts"
$env:TMP = $env:TEMP
$base = Join-Path $env:TEMP ("pytest-" + [guid]::NewGuid().ToString("N").Substring(0, 6))
python -m pytest -p no:cacheprovider --basetemp=$base -q -m "not live_llm" --cov=agent_core --cov-report=term --cov-report=json:artifacts/coverage-agentic-v07.json
python -m ruff check agent_core tests examples docs/performance_agentique
python -m mypy agent_core
python -m examples.benchmark_smoke --seed 31 --repetitions 2 --json artifacts/benchmark-smoke-070.json
python -m examples.benchmark_scaling --seed 31 --repetitions 5 --json artifacts/scaling-07-final.json
python -m docs.performance_agentique.sondes
python -m docs.performance_agentique.concurrence
```

Le lanceur Python de `.venv` pointait vers une installation absente. Pour cette mesure, j’ai utilisé Python 3.12.16 fourni localement par Codex, les dépendances de `.venv/Lib/site-packages` et le code du dépôt en priorité dans `PYTHONPATH`. Les métadonnées installées indiquent encore 0.4.0. J’ai vérifié le chemin d’import et la version 0.7.0 du code effectivement exécuté. Les répertoires temporaires ont été placés sous `artifacts` après un refus d’accès au dossier temporaire partagé de pytest. La couverture existante à la racine a été préservée.

Le fichier [mesures.json](mesures.json) contient les observations individuelles de charge, les résultats des sondes, les agrégats historiques et les empreintes des sept journaux d’essais. Les coûts historiques sont issus des prix consignés dans ces expériences. Les archives locales sous `artifacts` sont ignorées par Git. Elles ne sont pas nécessaires pour reproduire les essais synthétiques.

Pour les résultats historiques, j’ai réexécuté hors ligne les vérifications de `live-reasoning-expanded/summarize.py` sur les sept groupes, dont les 72 essais de `live-heldout-gpt55`. Elles recalculent les verdicts, comparent les manifestes, les identités d’essai, les quotas et l’usage. Pour le rejeu, j’ai reconstruit les lots d’outils du bras refactorisé initial à partir des noms et arguments enregistrés, réexécuté les lectures sur les ressources synthétiques et réinjecté les candidats finaux. Les identifiants techniques ont été recréés. L’historique des outils, le contenu final, le statut et le verdict concordent dans les 24 cas. Ce rejeu ne vérifie ni les décisions futures du modèle ni le transport Azure actuel.
