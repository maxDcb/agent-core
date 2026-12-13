# Mémoire partagée et résolution des tâches complexes

13 décembre 2026 · Branche `codex/agentic-memory` · Windows · Python 3.12.10

Sur les **12 configurations complexes** du banc Azure, la version finale obtient **12 réponses vérifiées contre 6**, avec **49,3 % de jetons et 50,9 % de temps en moins**. Le gain vient principalement des situations auparavant coûteuses qui échouaient. Sur les six configurations déjà réussies, les jetons baissent de 5,9 % et le temps augmente de 2,1 %.

Pour les commandes et les devis de cet essai, le mode simple résout les trois scénarios dans les deux API. Je le recommande comme point de départ. Le mode supervisé reste utile à évaluer sur des problèmes où une deuxième lecture critique améliore effectivement le résultat.

[Audit de référence](audit-resolution.md) · [Guide de configuration](../configuration-application.md) · [Sonde Azure](resolution_azure.py) · [Comparateur hors ligne](comparer_resolution.py) · [Sonde déterministe](audit_resolution.py)

## 1. Mesures Azure comparables

Le banc charge la référence `c219c62b5ed7509a1936ff975f8ec9a1f228be21` depuis une archive Git isolée et la version finale depuis le répertoire de travail. Tous les appels indiquent `gpt-5.5-2026-04-24`. L’acteur et le superviseur utilisent le même déploiement, avec effort faible. Moteur natif, contexte de 16 000 jetons, réserve de sortie de 1 200, plafond cumulé de 48 000 jetons, délai de 150 s par exécution. Les modes simples disposent de 8 appels et requêtes au maximum, les modes supervisés de 18, les étapes de correction de 2. Les modes sont comparés à budget identique entre versions. Les plafonds diffèrent entre modes.

Les jetons comprennent les entrées, y compris les entrées en cache, et les sorties rapportées par Azure. Le temps cumule les durées des appels à l’API de la bibliothèque, de l’entrée à la restitution du résultat, avec outils, validation et persistance. La synthèse est synchrone. Les mesures incluent tous les échecs. Elles n’estiment ni une facture ni la latence du premier jeton.

| Parcours sur les trois scénarios | Vérifiés avant → après | Appels | Jetons | Temps cumulé |
|---|---:|---:|---:|---:|
| Conversation directe | 2/3 → 3/3 | 15 → 13 | 26 817 → 20 337 | 26,90 → 20,93 s |
| Conversation approfondie | 0/3 → 3/3 | 49 → 24 | 134 234 → 49 568 | 156,21 → 55,09 s |
| **Toutes les conversations** | **2/6 → 6/6** | **64 → 37** | **161 051 → 69 905** | **183,11 → 76,03 s** |
| Tâche structurée simple | 2/3 → 3/3 | 17 → 13 | 35 919 → 21 822 | 44,35 → 20,97 s |
| Tâche structurée supervisée | 2/3 → 3/3 | 23 → 19 | 47 818 → 32 277 | 59,95 → 44,03 s |
| **Toutes les tâches structurées** | **4/6 → 6/6** | **40 → 32** | **83 737 → 54 099** | **104,30 → 65,00 s** |
| **Ensemble complexe** | **6/12 → 12/12** | **104 → 69** | **244 788 → 124 004** | **287,41 → 141,02 s** |

Le coût cumulé divisé par le nombre de succès vérifiés passe de **40 798 à 10 334 jetons** et de **47,90 à 11,75 s**. Les entrées hors cache diminuent de 159 933 à 71 706 jetons, les entrées en cache de 62 592 à 44 416 et les sorties de 22 263 à 7 882. Les relevés d’usage sont complets et chaque appel correspond à une seule requête fournisseur.

| Problème | Vérifiés | Jetons | Temps |
|---|---:|---:|---:|
| Commande à quatre lectures dépendantes | 3/4 → 4/4 | 74 522 → 38 488 | 85,64 → 47,42 s |
| Même commande avec douze informations supplémentaires | 3/4 → 4/4 | 77 519 → 56 466 | 84,65 → 57,65 s |
| Comparaison de trois devis avec tarif en mémoire | 0/4 → 4/4 | 92 747 → 29 050 | 117,13 → 35,96 s |
| Six cas complexes vérifiés sur les deux versions | 6/6 → 6/6 | 60 075 → 56 550 | 62,46 → 63,80 s |

**Critère de réussite.** La commande nécessite 70 unités et 7 unités de marge, 12 unités par carton et 5 places sur le premier site. La réponse attendue est `5|2`. Pour les devis, le tarif horaire de 17 est une contrainte en treizième position dont le nom de clé n’apparaît pas dans la question. La réponse attendue est `B38|195`. Le validateur exige le texte exact hors espaces périphériques et les quatre observations réussies de l’exécution, avec les bons arguments, contenus et révision. Une réparation est autorisée. Un modèle qui devine le bon texte sans les lectures échoue.

**Correction en plusieurs étapes.** Deux chaînes supplémentaires de quatre étapes, une par API, enregistrent puis corrigent un site, ajoutent douze références et redemandent le site sans citer sa clé. Elles réussissent chacune les quatre étapes sur les deux versions, sans réparation. Le coût total passe de 6 626 à 6 206 jetons et de 15,88 à 14,95 s. En les ajoutant au tableau principal, les 20 exécutions correspondent à 14 parcours, avec 14 → 20 résultats vérifiés, 114 → 79 appels, 251 414 → 130 210 jetons et 303,29 → 155,98 s.

### Versions et incertitude

| Série | Empreinte du code Python | Vérifiés complexes | Jetons complexes | Temps complexe |
|---|---|---:|---:|---:|
| [Référence](resolution-azure-before-1.jsonl) et [devis](resolution-azure-before-1-offers.jsonl) | `95415986` | 6/12 | 244 788 | 287,41 s |
| [Intermédiaire](resolution-azure-after-1.jsonl) et [devis](resolution-azure-after-1-offers.jsonl) | `b78009c2` | 10/12 | 165 059 | 180,55 s |
| [Finale](resolution-azure-after-2.jsonl) et [devis](resolution-azure-after-2-offers.jsonl) | `8842c51b` | 12/12 | 124 004 | 141,02 s |

La version intermédiaire a produit une réponse partielle sur la commande dense en tâche supervisée, auparavant réussie. Sur les devis, la conversation approfondie a consommé 46 509 jetons, dont sept appels de critique, puis a échoué. Les traces ne contiennent ni brouillons ni motifs détaillés de rejet. Le correctif associe chaque extrait aux arguments de l’outil et borne les critiques avec validation indépendante. Le passage final rejoue la série complète en ordre inverse dans chaque bloc. Les deux cas réussissent alors. Seule la version finale sert à la comparaison principale.

Il y a **un passage par version et configuration** dans cette série. Les deux commandes partagent les mêmes données. Les devis et le cas de rejet ont servi à la mise au point. Les variations du fournisseur, du cache et de l’ordre des appels peuvent expliquer une partie des écarts. Ces mesures décrivent le banc de développement. Une estimation de la fiabilité en production nécessiterait d’autres problèmes réservés à l’évaluation et plusieurs répétitions.

## 2. Rejeu des scénarios historiques

Les références sont les [huit tours conversationnels archivés](memoire-apres.json), champ `azure`, et les [trente exécutions structurées](taches-azure.jsonl), mode `local`. La [nouvelle mesure](resolution-azure-after-2-historical.jsonl) réutilise les deux dialogues et les trois blocs structurés avec les mêmes contrôles et la même version rapportée du modèle. La comparaison porte sur des sessions Azure différentes. Elle reste séparée du banc complexe.

| Scénario | Vérifiés avant et après | Jetons avant → après | Temps avant → après |
|---|---:|---:|---:|
| Dialogues sur un atelier, deux fenêtres | 8/8 | 9 707 → 8 816 | 24,04 → 21,99 s |
| Calcul avec lectures préparées | 3/3 | 4 994 → 5 015 | 5,11 → 3,94 s |
| Atelier avec JSON court | 12/12 | 8 033 → 7 969 | 13,41 → 13,56 s |
| Atelier avec catalogue | 12/12 | 16 478 → 16 415 | 15,80 → 14,49 s |
| Calcul supervisé | 3/3 | 10 746 → 9 350 | 21,44 → 17,81 s |
| **Total structuré** | **30/30** | **40 251 → 38 749** | **55,75 → 49,81 s** |

Les dialogues restent à 12 appels et les tâches à 36. Les tâches courtes coûtent presque autant. Le calcul supervisé explique l’essentiel du gain de jetons structuré.

## 3. Contrôles déterministes et stockage

La [référence locale](audit-resolution.json) et la [nouvelle mesure](resolution-apres.json) utilisent le même fournisseur déterministe sur les moteurs natif et LangGraph. Les jetons sont des **estimations des entrées**. Les durées locales excluent l’inférence. Les 210 lignes représentent des variantes de configuration d’une même commande, avec plusieurs budgets dont certains volontairement insuffisants.

| Contrôle | Avant | Après |
|---|---:|---:|
| Résultats vérifiés hors 12 réponses volontairement fausses | 138/198 | 184/198 |
| Fausses acceptations sur les 12 réponses toujours erronées | 0 | 0 |
| Contrainte sous une clé indirecte, résultat vérifié | 0/12 | 12/12 |
| Ancienne valeur visible pendant le changement, puis au tour suivant | 24/36 puis 20/36 | 0/36 puis 0/36 |
| Ancienne valeur réapparue après changement de validateur | 2/4 | 0/4 |
| Appels cumulés sur 210 configurations | 1 958 | 1 518 |
| Jetons d’entrée estimés sur 210 configurations | 2 609 040 | 2 222 292 |

Aucun succès de référence n’est perdu dans cette grille. Les 14 cas encore non vérifiés correspondent à 12 parcours nominaux et 2 réparations sous plafond. Au plafond de 24 appels, les profils nominaux donnent les valeurs suivantes sur le moteur natif. La durée est la médiane de trois essais.

| Profil | Appels | Entrée estimée | Temps local |
|---|---:|---:|---:|
| Conversation directe | 5 → 5 | 7 357 → 7 357 | 58,80 → 63,04 ms |
| Conversation supervisée | 15 → 7 | 18 610 → 10 749 | 86,85 → 69,59 ms |
| Conversation approfondie | 16 → 8 | 19 126 → 11 529 | 86,44 → 69,43 ms |
| Tâche simple | 5 → 5 | 7 479 → 7 479 | 70,00 → 73,15 ms |
| Tâche supervisée, réglage par défaut | 7 → 7 | 9 729 → 9 277 | 88,31 → 101,18 ms |
| Tâche avec réflexion à chaque lot | 11 → 11 | 14 302 → 13 850 | 111,73 → 114,68 ms |

**Sélection et persistance.** Sur la requête de 8 192 caractères, la sélection médiane de 12 faits passe de 55,316 à 0,869 ms à 512 clés et de 226,557 à 3,381 ms à 2 048 clés. Sur 64 tâches avec huit nouvelles clés par étape, l’ensemble des fichiers JSON, pages comprises, passe de 4 443 644 à 1 098 638 octets, soit **−75,3 %**. La médiane des huit dernières étapes passe de 25,02 à 23,24 ms. À huit clés stables, le volume reste à 920 708 octets et la durée passe de 13,03 à 13,80 ms. En conversation à 512 clés, la durée augmente de 49,91 à 51,42 ms. La relecture du journal reste un coût local. Les petites différences de temps local sont sensibles aux accès disque et à la charge de la machine.

## 4. Architecture et migration

Les deux API publiques conservent leurs cycles de vie. La conversation travaille sur un fil et ses tours. La tâche s’appuie sur un état reprenable et une continuation explicite. Les règles suivantes sont partagées.

| Priorité | Mécanisme | Conséquence pour l’application |
|---|---|---|
| P1 | [Réduction des faits](../../agent_core/memory/facts.py), corrections, retraits, changement de validateur et choix de synthèse | Déclarer les faits durables avec `MemoryUpdate`. Une correction peut écarter un ancien résumé et des messages sans rapport avec elle. Le journal reste disponible pour audit. |
| P1 | Contraintes actives prioritaires et sélection transmise à l’acteur et à la supervision | Utiliser `kind="constraint"` et conserver le type lors d’une correction. Avec trop de contraintes, les deux API échouent avant l’inférence. Le détail figure dans `result.error.detail`. |
| P1 | [Réservation des appels](../../agent_core/llm_budget.py), validation du brouillon, critique bornée et traçable | Autoriser des jetons pour les sorties et les réparations. Un brouillon doit passer les contrôles métier. Un plafond d’appels ne garantit pas la place future en jetons. |
| P2 | [Suivi de progression](../../agent_core/progress.py), observations récentes et stratégie de réflexion commune | Choisir `investigation_reflection`. La conversation avec validateur indépendant utilise `adaptive`, sinon `every_batch`. La tâche utilise `on_stagnation` par défaut. |
| P2 | [Projection réutilisée](../../agent_core/memory/task.py) et [pages immuables](../../agent_core/run_store.py) | Sauvegarder l’espace de noms entier, y compris `facts/`. Les branches partagent les pages de 16 faits. Aucune purge automatique. Les anciens lecteurs exigent des instantanés autonomes, disponibles pour les nouvelles écritures avec `incremental=False`. |

Les deux types de supervision utilisent des extraits bornés des huit dernières observations courantes. Les extraits facilitent la critique. Le validateur métier doit continuer à vérifier les preuves d’origine. La conversation avec validation indépendante et la tâche structurée limitent la critique finale à deux évaluations. En cas de désaccord, `result.verified` reste le critère à utiliser.

## 5. Reproduction

Le comparateur contrôle les couples scénario, profil et étape, les empreintes, les versions de modèle et les totaux de jetons. Les commandes suivantes fonctionnent hors ligne depuis la racine du dépôt.

```powershell
python -m docs.performance_agentique.comparer_resolution
python -m docs.performance_agentique.comparer_resolution --after 1
python -m docs.performance_agentique.audit_resolution --output audit-local.json
python -m pytest -m "not live_llm" -q --disable-warnings
```

Pour une nouvelle mesure Azure, configurer `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` et le cas échéant `AZURE_OPENAI_API_VERSION` et `AGENT_CORE_MODEL` dans le processus. Les commandes suivantes **engagent des appels payants**. Elles exigent des noms de sortie libres et une copie du dépôt qui contient le commit de référence.

```powershell
New-Item -ItemType Directory -Path mesures
foreach ($arm in "before", "after") {
    $block = if ($arm -eq "before") { 1 } else { 2 }
    $base = "mesures/resolution-azure-$arm-$block"
    python -m docs.performance_agentique.resolution_azure --live --arm $arm --block $block --output "$base.jsonl"
    python -m docs.performance_agentique.resolution_azure --live --arm $arm --block $block --offers --output "$base-offers.jsonl"
}
python -m docs.performance_agentique.comparer_resolution --directory mesures
python -m docs.performance_agentique.resolution_azure --live --arm after --historical --output mesures/historical.jsonl
```

La campagne de développement a effectué **331 requêtes Azure pour 600 603 jetons**, incluant la référence complexe, la version intermédiaire, la version finale et le rejeu historique. Les 31 tests distants de la suite générale ont été exclus. Les 644 tests locaux ont réussi, avec 87,20 % de couverture. Ruff et mypy passent également.
