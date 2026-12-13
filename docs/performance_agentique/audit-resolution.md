# Mémoire et résolution de tâches complexes

13 décembre 2026 · `codex/agentic-memory` · révision `c219c62` · Windows, Python 3.12.10

**Pour un travail autonome vérifiable, je choisirais le parcours structuré simple, avec une mémoire locale, un contrat de sortie adapté et un validateur métier.** Pour un dialogue, je conserverais le parcours direct et la mémoire adaptative. J’activerais le plan et la critique sur les familles de problèmes où ils améliorent les résultats vérifiés à budget égal.

La nouvelle mémoire apporte deux gains différents. En conversation, elle évite des synthèses. En tâche structurée, elle réduit les répétitions de contexte entre exécutions. La principale fragilité commune reste la sélection des faits. Une contrainte indispensable peut disparaître dès la première requête, avant toute tentative de raisonnement. En conversation, une note obsolète peut alors devenir la seule indication disponible.

[Résultats détaillés](audit-resolution.json) · [Sonde reproductible](audit_resolution.py) · [Mesures Azure en conversation](memoire-implementation.md) · [Mesures Azure en tâches structurées](taches-azure.md)

## 1. Ce que les optimisations ont réellement changé

L’analyse couvre la validation et la comptabilité de `95bfb95`, la mémoire conversationnelle de `5b39aee` et son extension structurée de `9a53417`. Le commit `c219c62` ajoute les mesures Azure. Les chiffres Azure ci-dessous proviennent des traces existantes du 12 décembre. Les nouvelles expériences du 13 décembre utilisent un fournisseur déterministe hors ligne.

| Mesure Azure GPT‑5.5 | Avant | Après | Lecture |
|---|---:|---:|---|
| Conversation, 2 dialogues de 4 tours | 13 244 jetons, 38,080 s | 9 707 jetons, 24,039 s | −26,7 % de jetons, −36,9 % de temps |
| Dont appels de réponse | 8 appels, 4 105 jetons | 8 appels, 4 748 jetons | +15,7 % de jetons |
| Dont synthèses mémoire | 8 appels, 9 139 jetons | 4 appels, 4 959 jetons | 4 180 jetons économisés |
| Tâches structurées, 30 exécutions par version | 64 499 jetons, 54,995 s | 40 251 jetons, 55,748 s | −37,6 % de jetons, +1,4 % de temps |
| Dont catalogue, 3 chaînes de 4 étapes | 41 073 jetons | 16 478 jetons | 24 595 jetons économisés |
| Trois autres scénarios structurés réunis | 23 426 jetons | 23 773 jetons | +347 jetons, soit +1,5 % |

**Conversation.** Les appels qui produisent la réponse consomment 643 jetons de plus. La réduction des appels mémoire explique l’intégralité du gain net. Les huit réponses sont vérifiées dans chaque version. Les deux dialogues rejouent le même atelier avec deux fenêtres d’historique. Les quatre tours dégradés de contrôle sont exclus. Sources [avant](memoire-mesures.json) et [après](memoire-apres.json), champ `azure`.

**Tâches structurées.** Le catalogue explique à lui seul davantage que l’économie totale du lot, qui atteint 24 248 jetons. L’entrée hors cache passe de 35 884 à 31 933 jetons, soit −11,0 %. Le nombre de requêtes reste à 36 par version. Les 30 résultats de chaque version sont vérifiés. Les jetons économisés ne se convertissent donc pas directement en baisse de facture ou de latence. [Traces par appel](taches-azure.jsonl)

Les comparaisons Azure incluent l’ajout de faits explicites par l’application. Elles ne permettent pas d’isoler l’effet du seul changement de code. Les lots sont petits et les scénarios diffèrent entre les deux parcours. Le [banc historique de problèmes complexes](README.md#3-ce-que-montrent-les-essais-avec-modèles-réels) mesurait 20/24 sur une révision antérieure. Il reste à mesurer la qualité de résolution de la branche actuelle sur ces problèmes.

## 2. Deux mémoires qui partagent les mêmes règles, avec des conséquences différentes

| Point de décision | Conversation | Tâches structurées |
|---|---|---|
| Continuité | Fil de session et journal des tours | Uniquement par `continue_run()` à partir d’une exécution terminée |
| Entrées du modèle | Note courante, faits sélectionnés, tours récents, référence d’archive si nécessaire | Objectif, contraintes, faits sélectionnés, consigne courante et historique borné du parent immédiat |
| Correction | Le registre est mis à jour. La note précédente peut survivre | La correction écarte la note et l’historique du parent |
| Synthèse par défaut | `auto` avec politique adaptative | `local` sans appel dédié |
| Reprise | Session, historique, reprise d’outil en attente | Point de reprise structuré, résultats intermédiaires, outils en attente et validation liée à l’exécution |

Les deux parcours distinguent les données de l’application et les faits publiés par un validateur indépendant. Un second `set` incompatible crée un conflit. `correct` le résout et `revoke` retire la valeur active. Une sortie rejetée est écartée de la reprise normale. Un résultat complet sans validateur peut encore figurer dans l’historique, avec un niveau de confiance inférieur. [Règles de mémoire](../../agent_core/memory/facts.py#L49) · [Validation](../../agent_core/acceptance.py#L98)

La réduction structurée protège bien les chaînes longues contre la répétition de texte. Dans la [sonde de 25 étapes](memoire-taches.md#mesure-comparative-locale), le dernier appel passe de 106 695 à 3 032 caractères et la première réponse rejetée ne réapparaît plus. En contrepartie, si une correction concerne seulement le nombre de participants, le texte du parent peut aussi perdre une décision indépendante, comme le choix d’une salle. Conserver ce choix dans un fait dédié, ou le relire lorsqu’une preuve récente est exigée. [Sélection de l’historique](../../agent_core/memory/task.py#L207)

## 3. Les défauts de mémoire reproduits

### Priorité 1 · Une ancienne note peut contredire le registre

La sonde enregistre `site_code=OLD-71` et une première synthèse qui reprend cette valeur. Elle envoie ensuite une correction vers `NEW-82` ou un retrait, ajoute un ou douze autres faits, puis demande où livrer. Une seule synthèse intervient sur les quatre étapes. Les marqueurs sont absents des questions et des réponses brutes. Cela permet d’isoler précisément la note et les faits.

| Contenu visible au quatrième appel | Conversation | Tâche structurée |
|---|---|---|
| Correction suivie d’un autre fait | Ancienne et nouvelle valeurs | Nouvelle valeur |
| Retrait suivi d’un autre fait | Ancienne valeur et retrait | Retrait |
| Correction puis 12 faits, question indirecte | **Ancienne valeur seule** | Aucune des deux valeurs |
| Retrait puis 12 faits, question indirecte | **Ancienne valeur seule** | Aucune valeur ni indication de retrait |
| Correction puis 12 faits, clé exacte dans la question | Ancienne et nouvelle valeurs | Nouvelle valeur |
| Révision d’environnement différente | Aucune des deux valeurs | Aucune des deux valeurs |

Les observations sont identiques avec les moteurs natif et LangGraph. En conversation, elles se reproduisent avec les fenêtres d’historique de 256 et 16 000 jetons. Elles décrivent le contenu envoyé au fournisseur. La fréquence des erreurs d’un modèle réel face à cette contradiction reste inconnue.

**Cause.** La [construction du contexte](../../agent_core/context_assembler.py#L73) ajoute la note du fil aux faits sélectionnés. Une [mise à jour adaptative simple](../../agent_core/orchestrator.py#L463) peut reconduire la note précédente. Le [parcours structuré](../../agent_core/memory/task.py#L119) invalide cette note dès la correction.

**Correction proposée.** Écarter la note périmée dès le tour qui applique la correction, puis empêcher sa réutilisation lors du prochain enregistrement ou d’une reprise. Conserver l’historique brut pour l’audit. À terme, lier les notes aux clés dont elles dépendent afin de préserver les décisions indépendantes. Le test doit aussi couvrir une synthèse différée qui termine après la correction.

### Priorité 1 · Une contrainte épinglée peut être omise dès sa création

Le [sélecteur partagé](../../agent_core/memory/facts.py#L181) classe les clés exactes, le nombre de mots communs, l’épinglage puis la récence. Le type `constraint` n’obtient aucune priorité particulière. Par défaut, tous les faits sont épinglés et la sélection s’arrête à 12 éléments et 4 000 caractères. À score égal, l’ordre d’insertion décide. Le planificateur protège ensuite les éléments déjà retenus.

Dans le test de commande détaillé plus bas, douze champs secondaires précèdent une contrainte de sept unités. Avec la clé `buffer_sku` et la demande anglaise « safety allowance », elle manque dans **12 parcours sur 12**. En renommant simplement la clé `allowance`, les **12 parcours sur 12** aboutissent à un résultat vérifié. Les six modes traversent le même sélecteur sur deux moteurs. Ce sont douze configurations du même problème. Le fournisseur simulé refuse de deviner une contrainte absente.

**Correction proposée.** Réserver une place aux contraintes déclarées indispensables, signaler celles qui ne rentrent pas et permettre une nouvelle sélection après une erreur de validation. En attendant, intégrer les invariants dans `spec.constraints` ou dans la demande courante, avec les mêmes valeurs que le registre. Les clés facultatives peuvent utiliser `pinned=False`.

### Priorité 1 · Un changement de validateur peut réactiver une valeur remplacée

L’application fournit `OLD-71`, un validateur version 1 la corrige en `NEW-82`, puis le service redémarre avec la version 2. Avant redémarrage, les deux parcours voient seulement `NEW-82`. Ensuite, la conversation retrouve `OLD-71`, tandis que la tâche structurée ne retrouve aucune valeur.

Le [journal conversationnel](../../agent_core/memory/facts.py#L114) filtre les événements du validateur incompatible avant de réduire l’historique. La correction disparaît et la première déclaration redevient active. Le [point de reprise structuré](../../agent_core/memory/task.py#L107) conserve seulement le dernier état de chaque clé. Il l’écarte si sa provenance devient incompatible. Définir une règle commune qui marque la valeur comme à revérifier et empêche le retour silencieux d’une ancienne déclaration.

## 4. Résoudre une tâche à quatre lectures dépendantes

La commande F17 indique 70 unités et la référence A21. Cette référence donne une capacité de 12 unités par boîte et désigne le dépôt L22. L22 dispose de cinq places et renvoie vers R13, qui en a trois. Une contrainte de mémoire ajoute sept unités de réserve. Le résultat attendu est donc sept boîtes réparties en **5 et 2**. Sans la réserve, le calcul donnerait **5 et 1**. Les clés des trois dernières lectures se découvrent au fur et à mesure. Les préparer avec `initial_reads` fausserait le test.

Le fournisseur déterministe calcule à partir des données effectivement présentes dans les messages. Les outils, artefacts, journaux, budgets, validations et reprises de contexte utilisent le code de la bibliothèque. Le validateur exige le texte exact `5|2` et les quatre observations avec leurs arguments, leur contenu et leur révision. La supervision suit un scénario fixé. La critique approuve même un brouillon erroné pour éprouver le contrôle indépendant.

### Coût du chemin nominal

| Mode | Appels | Entrée estimée cumulée | Temps local médian | Appels avec une réparation réussie |
|---|---:|---:|---:|---:|
| Conversation directe | 5 | 7 357 | 58,8 ms | 6 |
| Conversation `investigate` | 15 | 18 610 | 86,9 ms | 17 |
| Conversation `deep_investigate` | 16 | 19 126 | 86,4 ms | 19 |
| Tâche simple | 5 | 7 479 | 70,0 ms | 6 |
| Tâche avec plan et critique, réflexion sur stagnation | 7 | 9 729 | 88,3 ms | 9 |
| Tâche avec réflexion après chaque lot | 11 | 14 302 | 111,7 ms | 13 |

Les six modes aboutissent ici. Le plafond de 24 appels laisse de la marge, les réponses sont en texte et la mémoire fonctionne en local. Temps du moteur natif sur trois passages, persistance comprise, sans réseau ni inférence réelle. L’[estimateur interne](../../agent_core/context_planner.py#L489) divise par quatre le nombre de caractères sérialisés et arrondit au supérieur. Il inclut les définitions d’outils et les formats de réponse transmis. Ces volumes excluent les sorties et ne représentent pas des usages facturés.

La conversation supervisée ajoute un plan, quatre réflexions, quatre décisions et une reformulation. Le mode approfondi ajoute une critique. La tâche structurée avec réflexion sur stagnation ajoute seulement un plan et une critique sur ce parcours. Les quatre lectures différentes ne déclenchent aucune réflexion. La charge de supervision dépend donc davantage du nombre de lots et de la politique de contrôle que de la taille de la mémoire.

### Où les contraintes disparaissent pendant le raisonnement

Le texte de la réserve contient un marqueur unique. Il apparaît dans les cinq appels de l’acteur conversationnel et dans le rendu final. **Aucun des dix appels de supervision de la conversation approfondie** ne le reçoit, y compris le plan et la critique. Les sorties de supervision simulées n’inventent ni ne recopient cette valeur. Les onze appels structurés avec réflexion systématique la reçoivent.

Le [contrôleur conversationnel](../../agent_core/investigation_controller.py#L1382) construit ses requêtes à partir de la demande, de l’état d’investigation, de résultats d’outil ou du brouillon. Une valeur peut circuler indirectement si un état ou un brouillon la mentionne. Le [contrôleur structuré](../../agent_core/structured_investigation.py#L328) reprojette les faits sélectionnés et la nouvelle instruction à chaque supervision. Partager en conversation une petite projection des contraintes actives entre acteur, planificateur et critique éviterait de demander au contrôleur de juger un calcul dont une donnée lui manque.

### Ce que fait réellement la critique finale

En mode conversation approfondie, `require_final_critique=True` entraîne une critique du brouillon dans le parcours ordinaire. Lorsque la dernière réflexion et la décision concluent directement après le quatrième outil, le [chemin de décision](../../agent_core/investigation_controller.py#L840) mène au rendu final sans passer par l’[examen du brouillon](../../agent_core/investigation_controller.py#L929). Le cas `early_final` mesure 14 appels, zéro critique et un résultat vérifié. Même sur le chemin ordinaire, le rendu peut reformuler le texte après la critique.

La [critique structurée](../../agent_core/structured_investigation.py#L193) lie son avis au contenu candidat et à l’index des preuves. Elle limite les revues à deux, le brouillon à 24 000 caractères, les résultats récents aux huit derniers et les extraits à 5 000 caractères. Elle peut aussi manquer lorsque le budget est épuisé. Pour un résultat à forte dépendance aux preuves, l’application doit vérifier les observations attendues et les règles métier sur le résultat réellement livré.

Sur les douze combinaisons mode et moteur, une erreur initiale se corrige avec une réparation et 24 appels disponibles. Une réponse systématiquement fausse produit douze résultats partiels, sans fausse réussite vérifiée. Le validateur indépendant constitue ici le contrôle décisif. Le test ne mesure pas l’aptitude d’un modèle à trouver lui-même une meilleure stratégie.

### Budget et perte d’une réponse déjà calculée

| Plafond d’appels | Conversation directe | Investigation conversationnelle | Conversation approfondie | Tâche simple | Plan et critique | Réflexion systématique structurée |
|---|---|---|---|---|---|---|
| 5 | Vérifié | 2 lectures | 2 lectures | Vérifié | 4 lectures | 3 lectures |
| 7 | Vérifié | 2 lectures | 2 lectures | Vérifié | Vérifié | 4 lectures |
| 9 | Vérifié | 3 lectures | 3 lectures | Vérifié | Vérifié | Vérifié sans critique |
| 14 | Vérifié | Bon brouillon perdu | Bon brouillon perdu | Vérifié | Vérifié | Vérifié |
| 15 | Vérifié | Vérifié | Bon brouillon perdu après critique | Vérifié | Vérifié | Vérifié |
| 16 | Vérifié | Vérifié | Vérifié | Vérifié | Vérifié | Vérifié |

« Lectures » indique le nombre d’observations obtenues sans résultat vérifié. Les coûts ci-dessus dépendent du scénario. Une sortie JSON, une réparation, une tentative réseau supplémentaire ou une synthèse modifient ces seuils.

Le cas le plus utile à corriger est la conversation approfondie à 15 appels. L’acteur a calculé `5|2`, les quatre preuves sont présentes et la critique a approuvé ce brouillon. L’appel de rendu est bloqué par le budget. Le [repli sur l’état](../../agent_core/investigation_controller.py#L1153) reconstruit alors un texte qui perd la réponse. Le validateur le refuse. Le défaut se reproduit sur les deux moteurs, également après une réparation à 18 appels. La tâche structurée à six appels peut valider directement la réponse exacte, avec la critique indisponible.

**Priorité 1.** Réserver la capacité de finalisation et essayer la validation du brouillon complet si le rendu est impossible. Appliquer le contrat de sortie, les exigences de preuves et les restrictions de revue avant toute publication. Refuser les brouillons incomplets ou non vérifiables. Donner priorité à une réparation métier avant de consacrer le dernier appel à une critique facultative.

### Limites que la configuration seule ne rend pas évidentes

Avec `llm_max_output_tokens=900`, `memory_max_output_tokens=512`, des noms de modèles distincts et seulement un budget de nombre d’appels, la sonde a relevé les options suivantes à l’entrée du fournisseur.

| Appel | Modèle sélectionné | Plafond reçu sans politique de contexte | Avec réserve de 900 et fenêtre de 16 000 |
|---|---|---:|---:|
| Conversation directe | Principal | 900 | 900 |
| Acteur conversationnel en investigation | Principal | Non renseigné | 900 |
| Plan, réflexion, décision et critique conversationnels | Mémoire | Non renseigné | 900 |
| Rendu conversationnel | Principal | 900 | 900 |
| Boucle structurée avec outils | Principal | Non renseigné | 900 |
| Plan, réflexion et critique structurés | Principal | 6 000 | 900 |

**Précision pour l’intégration.** `llm_max_output_tokens` seul ne garantit pas un plafond uniforme. `memory_action="local"` évite la synthèse de mémoire après le tour. Une investigation conversationnelle utilise encore le modèle mémoire pour sa supervision. En mode approfondi, il reçoit aussi l’effort `high` par défaut. Vérifier la disponibilité de ce déploiement. Un plafond non renseigné laisse le comportement au fournisseur.

Pour des sorties courtes similaires, utiliser ensemble `LLMContextPolicy` en mode `enforce`, une réserve de sortie adaptée, `llm_max_output_tokens` et un `LLMBudget` cumulé. La réserve s’applique quand l’appel ne spécifie pas déjà de plafond. Le budget d’une continuation repart à zéro. L’application doit suivre le solde de la chaîne. [Options conversationnelles](../../agent_core/investigation_controller.py#L1584) · [Boucle structurée](../../agent_core/structured_tasks.py#L1693) · [Supervision structurée](../../agent_core/structured_investigation.py#L341) · [Planificateur](../../agent_core/context_planner.py#L223)

## 5. Coûts qui restent quand le contexte est borné

La sonde enchaîne 64 étapes avec huit mises à jour de 64 caractères chacune. Une série réutilise les huit mêmes clés, l’autre introduit huit nouvelles clés par étape. L’acteur renvoie toujours le même accusé de réception. Mémoire locale, moteur natif, historique conversationnel réglé à 2 048. Mesures des séries séquentielles, sans inférence distante.

| Parcours | Entrée estimée des messages, étapes 32 → 64 | Temps médian des 8 dernières étapes, à 8 → 64 | Stockage sélectionné à 64 |
|---|---:|---:|---:|
| Conversation, 8 clés stables | 1 907 → 1 907 | 16,60 → 48,35 ms | 339 266 octets de session |
| Conversation, 512 clés à la fin | 1 936 → 1 936 | 16,80 → 49,91 ms | 339 266 octets de session |
| Tâches, 8 clés stables | 881 → 881 | 14,07 → 13,03 ms | 920 708 octets d’états |
| Tâches, 512 clés à la fin | 1 051 → 1 051 | 15,34 → 25,02 ms | 4 443 644 octets d’états |

Les tailles indiquent le volume présent sur disque en fin de série. Les sessions excluent les traces et les résultats d’exécution. Les états structurés correspondent à la somme des `state.json` terminaux. Les séries se comparent à l’intérieur de chaque parcours. Les mesures d’entrée de cette section portent uniquement sur les messages.

- **Conversation.** Le nombre de jetons se stabilise tandis que le temps local augmente même à nombre de clés constant. Le journal des tours est encore parcouru pour reconstruire les faits. L’[écriture segmentée](memoire-implementation.md#stockage-et-temps-locaux) a déjà réduit les écritures, mais le coût de lecture, de réduction et d’archivage mérite un profilage distinct.
- **Tâches.** À 512 clés, les instantanés occupent **4,83 fois** le volume des états à huit clés. Les nouveaux faits font passer les états cumulés de 1,34 Mo à l’étape 32 à 4,44 Mo à l’étape 64. Le [magasin incrémental](../../agent_core/run_store.py#L70) optimise les sauvegardes pendant l’exécution. Chaque état terminal embarque la carte des faits. Avec une croissance linéaire du nombre de clés et la conservation de tous les résultats, le volume cumulé des cartes croît quadratiquement.
- **Sélection.** Pour une requête synthétique de 8 192 caractères, la médiane de cinq sélections après échauffement passe de 2,6 ms à 32 clés à 55,3 ms à 512 et 226,6 ms à 2 048. Douze faits sont rendus dans les trois cas. Le [classement](../../agent_core/memory/facts.py#L181) balaie les clés et cherche chaque clé dans le texte. La [projection structurée](../../agent_core/memory/task.py#L131) inclut tout le contexte dans cette recherche et la supervision la recalcule. Ces mesures isolées ne doivent pas être additionnées aux temps de la série précédente.

La première optimisation technique à tester est une projection réutilisable entre les appels d’une même tâche, invalidée lors de tout changement de contexte, de faits, de périmètre, de révision ou de validateur. Pour les chaînes où de nouvelles clés arrivent à chaque étape, évaluer ensuite des instantanés périodiques et des changements intermédiaires partageables entre branches. Vérifier la reprise après interruption et la suppression d’une branche avant toute migration du stockage.

## 6. Reprise, synthèse différée et stagnation

**Reprise.** Une nouvelle exécution indépendante ne récupère pas la mémoire d’un parent. Une [continuation](../../agent_core/run_service.py#L161) démarre depuis une source terminée, tandis que `resume()` reprend la même exécution. Le [test de reprise d’outil](../../tests/test_structured_memory.py#L213) vérifie la persistance des faits, le refus d’une spécification modifiée et la répétition du retour d’outil sans double application. Les observations héritées servent de contexte historique. Une preuve exigée pour la nouvelle étape doit être obtenue à nouveau.

**Synthèse différée.** Sur le [catalogue Azure](taches-azure.md#coût-de-la-synthèse-optionnelle), le mode local a pris 5,194 s pour 5 494 jetons en médiane. Le contrôle adaptatif différé a pris 5,750 s avant retour et 10,374 s avec attente pour 7 840 jetons, sur une seule chaîne. Le traitement différé peut raccourcir le délai visible d’une synthèse. Une continuation déjà créée garde son propre instantané. Le [gestionnaire différé](../../agent_core/memory/deferred.py#L31) utilise un seul travailleur par instance, limite les travaux en attente ou en cours à huit et conserve les 64 derniers rapports en mémoire. Collecter régulièrement les coûts et suivre les publications obsolètes ou refusées. La note locale reste disponible après une interruption.

**Stagnation.** Le [signal de répétition](../../agent_core/progress.py#L19) compare l’action, les arguments et le statut. Il comptabilise séparément les changements de contenu. En mode [`on_stagnation`](../../agent_core/structured_investigation.py#L83), une réflexion se déclenche quand le compteur atteint exactement trois répétitions. Une interrogation périodique dont le contenu évolue peut donc déclencher une réflexion. À l’inverse, des lectures différentes qui ne réduisent aucune incertitude remettent le compteur à zéro. C’est une limite déduite du code. Pour des problèmes exploratoires, mesurer aussi les questions résolues, les preuves manquantes et l’évolution des erreurs du validateur.

## 7. Ordre de travail recommandé

Les changements mis en œuvre et les mesures comparatives figurent dans le [bilan après implémentation](resolution-apres.md). Les constats ci-dessous décrivent la version de référence.

| Priorité | Changement | Critère d’acceptation |
|---|---|---|
| 1 | Invalider les notes obsolètes et unifier les changements de validateur | Après correction ou retrait, aucune ancienne valeur ne redevient la seule instruction disponible, y compris après redémarrage |
| 1 | Protéger les contraintes indispensables et les partager avec les superviseurs | Les douze cas avec clé indirecte récupèrent la contrainte ou signalent explicitement son absence avant calcul. Plan et critique reçoivent les invariants pertinents |
| 1 | Conserver le candidat complet, réserver la finalisation et préciser la sémantique de la critique | Valider le bon brouillon quand le rendu est indisponible, rejeter tous les résultats faux, tracer chaque critique omise |
| 2 | Adapter la supervision aux échecs observés | À plafond identique, démontrer un gain de résultats exacts ou une baisse des appels par réussite sur des problèmes variés |
| 2 | Réutiliser la projection et réduire la duplication des états terminaux | Comparer les temps à 512 et 2 048 clés, le stockage et la reprise avec des branches et des interruptions |

**Prochaine expérience avec un modèle réel.** Rejouer les huit problèmes historiques et ajouter des commandes à lectures dépendantes, corrections tardives, retraits, changements de validateur et longues listes de contraintes. Comparer à données, outils, réserve de sortie, plafond de requêtes et validateur identiques. Faire varier séparément la transmission des faits, la synthèse et la supervision. Alterner l’ordre, répéter par problème et publier les résultats par famille. Rapporter les succès exacts vérifiés, les fausses acceptations, les contraintes oubliées, les appels et jetons par réussite en incluant les échecs, les entrées hors cache et les latences visibles et complètes. L’usage manquant doit rester inconnu.

## Reproduction et portée

Depuis la racine du dépôt, avec les dépendances de développement installées, exécuter les commandes suivantes. Le nom de sortie conserve la mesure de référence.

```powershell
python -m pytest -m "not live_llm" -q --disable-warnings
python -m docs.performance_agentique.audit_resolution --output audit-local.json
```

La suite existante donne **604 tests réussis et 31 tests distants exclus**. La nouvelle sonde couvre 105 configurations de la commande sur chacun des deux moteurs, soit 210 lignes, plus 36 cas de correction ou de retrait et quatre cas de changement de validateur. Les parcours nominaux à 24 appels sont répétés trois fois pour la durée. Hors chronométrage, aucune différence entre moteurs n’apparaît sur les champs comparés. Les échecs par plafond volontairement insuffisant sont conservés dans le fichier.

Le [fichier de mesures](audit-resolution.json) sépare `order`, `memory`, `policy`, `scaling` et `ranking`. Les cas `wrong_once` et `wrong_always` éprouvent les réparations. Les cas `dense_alias` et `dense_exact` isolent la sélection. Les cas `caps` et `caps_context` enregistrent les options reçues par rôle. Les durées locales peuvent varier selon le stockage et les processus concurrents.

L’expérience mesure ce que le moteur rend visible, les décisions qu’il applique et sa capacité à livrer un résultat contrôlé. Un seul problème déterministe décliné en plusieurs configurations ne fournit pas un taux de réussite généralisable à des missions réelles. Aucun nouvel appel payant n’a été effectué.
