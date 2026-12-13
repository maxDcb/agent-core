# Audit de la mémoire des tâches structurées autonomes

12 décembre 2026 · Branche `codex/agentic-memory` · Référence `5b39aee`

**Avant correction, une réponse rejetée restait visible dans les 24 requêtes suivantes d’une chaîne de 25 tâches.** Après correction, aucune de ces requêtes ne la contient. Le résultat brut et son verdict restent consultables dans la tâche d’origine.

## Périmètre et constats

Le commit `95bfb95` avait déjà apporté aux tâches la validation des candidats, la comptabilité des appels, les lectures indépendantes et la persistance incrémentale. Le commit `5b39aee` a ajouté les changements de mémoire au validateur partagé, puis utilisé ces changements principalement dans le journal conversationnel.

| Priorité | Constat à la révision de référence | Traitement |
|---|---|---|
| P0 | `AgentRunService.continue_run` acceptait un run terminé même si le candidat était rejeté ou incomplet. `StructuredTaskRunner.continuation_checkpoint` copiait tous les messages hors système. | Filtrer avant d’assembler la requête. Conserver le verdict, l’identité du candidat et les références aux preuves. Remplacer la réponse inutilisable par un avertissement. |
| P0 | Les brouillons et diagnostics des réparations précédentes devenaient du contexte actif. Le compteur de réparations parcourait aussi les retours hérités. | Transmettre uniquement la réponse finale utilisable et des groupes complets d’outils récents. Chaque tâche garde son propre droit à réparation et doit apporter ses propres preuves. |
| P0 | La portée déclarée était contrôlée. Les permissions héritées des réglages, la révision d’environnement et la politique de validation pouvaient changer entre deux tâches. | Vérifier les permissions effectives. Une nouvelle révision repart à vide. Une nouvelle politique écarte les données du validateur et la prose antérieure. |
| P1 | Les changements du validateur figuraient dans les métadonnées sans alimenter la tâche suivante. Le planificateur et le critique ne recevaient pas la consigne de continuation. | Partager la réduction et le classement des faits, contraintes et tâches avec les conversations. Projeter la sélection et la consigne dans les phases de l’investigation. |
| P1 | Chaque continuation recopiait le contexte de toute la chaîne et répétait le contexte de la tâche en cours. | Garder le dernier état de chaque clé et borner la relecture à la source immédiate. Réutiliser le préfixe immuable du magasin JSON pour les grandes tables de faits. |
| P2 | La synthèse adaptative et différée dépendait de la session conversationnelle. | Partager le synthétiseur, ses limites et sa file de travail. Publier une note uniquement sur le point de reprise et la génération qui ont créé la demande. |

## Contrat retenu

Une nouvelle exécution reste isolée, même avec le même parent ou fil. Seul un appel explicite à `continue_run` transmet la mémoire. Une branche déjà créée garde sa propre copie. `resume` restaure la tâche courante. Les options de mémoire font partie de l’empreinte de la spécification dès sa création.

Le mode local par défaut préserve le nombre d’appels des applications existantes. `memory_action="auto"` suit la configuration de synthèse et `"synthesize"` demande une note au modèle. Une erreur de synthèse laisse la réponse validée et les changements explicites disponibles. Le service gère le travail différé. Le runner utilisé seul effectue les synthèses demandées de manière synchrone.

Voir le [contrat des tâches autonomes](../memory_and_artifacts.md#autonomous-task-memory) et les [tests de régression](../../tests/test_structured_memory.py).

## Mesure comparative locale

La [sonde](memoire_taches.py) exécute une tâche puis 24 continuations avec le moteur natif, un contexte de 2 048 caractères et un fournisseur simulé. Le validateur rejette la première réponse, sans réparation, puis accepte les 24 suivantes. La même sonde a été exécutée avec le paquet extrait de `5b39aee` et avec les changements locaux, sous Windows et Python 3.12.10.

| Indicateur | Référence | Après |
|---|---:|---:|
| Appels du modèle | 25 | 25 |
| Requêtes ultérieures contenant la réponse rejetée | 24 | 0 |
| Caractères du premier appel | 2 814 | 2 814 |
| Caractères du cinquième appel | 20 135 | 3 032 |
| Caractères du dernier appel | 106 695 | 3 032 |
| Caractères cumulés | 1 368 966 | 75 493 |
| Octets écrits par le magasin de runs | 5 094 941 | 1 306 927 |

La sonde additionne les longueurs des contenus de messages et les tailles de chaque écriture atomique du magasin de runs. Elle exclut SQLite et les artefacts. La baisse de 94,5 % du volume de texte tient notamment à la suppression de l’historique répété. Le contexte synthétique est volontairement redondant. Cette mesure ne permet pas de déduire une économie de jetons, un gain de précision ou une réduction de latence chez un fournisseur réel.

La sélection pour le modèle est bornée. Le nombre de clés distinctes conservées sur disque peut encore augmenter. Les anciens contextes restent dans leurs propres points de reprise. Une application doit déclarer les éléments durables et fournir le contexte détaillé dont la nouvelle tâche a besoin.

## Reproduction

La suite locale a réussi 604 tests avec 86,92 % de couverture. Les 31 tests `live_llm` ont été exclus. Ruff et mypy passent. Les contrôles de mémoire couvrent les moteurs natif et LangGraph.

Exécuter la sonde depuis la racine du dépôt. Pour reproduire la référence, utiliser le même fichier avec le paquet `agent_core` de la révision indiquée.

```powershell
python -m docs.performance_agentique.memoire_taches
python -m pytest -m "not live_llm" --cov=agent_core
python -m ruff check
python -m mypy agent_core
```
