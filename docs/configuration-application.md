# Configurer agent-core dans une application Python

Ce guide utilise la révision `c219c62` de `codex/agentic-memory`, Azure OpenAI et les deux moteurs natifs. Le cas de départ est une tâche JSON courte, sans outil, avec une correction à l’étape suivante. Si l’application gère déjà les conversations, elle peut conserver ses sessions.

## 1. Installer la révision testée

Depuis l’environnement virtuel de l’application, avec Python 3.11 ou supérieur et un accès Git au dépôt, exécuter la commande suivante. Conserver la même référence dans les dépendances de l’application.

```powershell
python -m pip install "agent-core @ git+https://github.com/maxDcb/agent-core.git@c219c62b5ed7509a1936ff975f8ec9a1f228be21"
python -c "import agent_core; from agent_core import MemoryUpdate; print(agent_core.__file__)"
```

En développement local, `python -m pip install -e E:\Dev\agent-core` permet de suivre le dépôt sur disque. Le numéro de version affiché par cette branche est encore `0.7.0`. L’identifiant Git permet de retrouver précisément le code testé.

## 2. Injecter la configuration au démarrage

L’application charge les variables dans son environnement avant de construire `CoreSettings`. Si elle utilise un fichier `.env`, elle doit le charger elle-même. La bibliothèque ne lit pas ce fichier automatiquement.

| Variable lue par l’exemple | Valeur |
|---|---|
| `AZURE_OPENAI_ENDPOINT` | URL racine de la ressource Azure, par exemple `https://<ressource>.cognitiveservices.azure.com` |
| `AZURE_OPENAI_API_KEY` | Clé injectée par le gestionnaire de secrets de l’application |
| `AZURE_OPENAI_API_VERSION` | Version utilisée avec cette URL, par défaut `2025-01-01-preview` dans cette révision |
| `AGENT_CORE_MODEL` | Nom exact du déploiement sur cette ressource. Le banc d’essai utilise `gpt-5.5` |
| `AGENT_CORE_DATA_DIR` | Répertoire persistant et accessible en écriture, par exemple `E:\AppData\mon-app\agent-core` |

Éviter de journaliser la configuration complète. Les fichiers d’exécution contiennent aussi les entrées, les sorties et les points de reprise. Réserver leur accès à l’application.

## 3. Tester une première tâche puis une correction

Copier le bloc dans `test_integration.py` et lancer `python test_integration.py`. Avec la configuration Azure, le premier passage réussi envoie deux requêtes payantes. Le test doit obtenir **4 tables, puis 6**. L’application recalcule la valeur attendue à partir de ses propres données pour vérifier le résultat. Ce calcul simple sert uniquement à tester l’intégration.

```python
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from agent_core import (
    AcceptancePolicy, AcceptanceResult, AgentRunService, CoreSettings,
    JsonFileRunStore, LLMBudget, LLMContextPolicy, MemoryUpdate, RunContext,
    StructuredOutputContract, StructuredTaskSpec,
)
from agent_core.spi import PolicyEngine, ToolRegistry, build_provider

root = Path(os.environ["AGENT_CORE_DATA_DIR"]).resolve()
root.mkdir(parents=True, exist_ok=True)
model = os.environ["AGENT_CORE_MODEL"]

settings = CoreSettings(
    llm_provider="azure_openai",
    llm_model_backend="native",
    agent_kernel_backend="native",
    azure_openai_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
    model=model,
    memory_model=model,
    memory_synthesis="adaptive",
    memory_async=False,
    memory_reasoning_effort="low",
    llm_timeout_seconds=45,
    llm_max_output_tokens=900,
    session_file=root / "sessions" / "session.json",
    artifacts_directory=root / "artifacts",
    allowed_read_roots=[],
    allowed_http_hosts=[],
    allowed_http_methods=[],
)

# En production, ces données viennent du dossier métier correspondant à chaque étape.
job = "atelier-demo-01"
initial_id, correction_id = f"{job}-1", f"{job}-2"
participants = {initial_id: 24, correction_id: 32}
capacity = 6


def verify(candidate):
    count = participants[candidate.context.run_id]
    expected = (count + capacity - 1) // capacity
    valid = candidate.output == {"tables": expected}
    return AcceptanceResult("accepted" if valid else "rejected")


service = AgentRunService(
    settings=settings,
    provider=build_provider(settings),
    tool_registry=ToolRegistry(),
    policy_engine=PolicyEngine(),
    run_store=JsonFileRunStore(root / "runs"),
    acceptance=AcceptancePolicy(verify, version="tables-v1", max_repairs=0),
)
context = RunContext(
    namespace_id="client-demo",
    parent_id=job,
    application_context={"environment_revision": "catalogue-v1"},
)
spec = StructuredTaskSpec(
    task_id="tables",
    system_prompt="Utilise les valeurs à jour de la mémoire. Respecte le schéma JSON.",
    objective="Calcule le nombre minimal de tables pour tous les participants.",
    output_contract=StructuredOutputContract(
        name="tables",
        schema={
            "type": "object",
            "properties": {"tables": {"type": "integer"}},
            "required": ["tables"],
            "additionalProperties": False,
        },
    ),
    memory_action="local",
    memory_updates=(
        MemoryUpdate("participants", str(participants[initial_id])),
        MemoryUpdate("places_par_table", str(capacity), kind="constraint"),
    ),
    investigation=False,
    allowed_tools=[],
    max_tool_calls=0,
    max_iterations=2,
    max_schema_repairs=0,
    reasoning_effort="low",
    deadline_seconds=90,
    llm_context_policy=LLMContextPolicy(
        max_context_tokens=16_000, reserved_output_tokens=900, safety_margin_tokens=256,
    ),
    llm_budget=LLMBudget(
        max_calls=1, max_provider_requests=1, max_output_tokens=900, max_total_tokens=16_000,
    ),
)


def check(result, start):
    elapsed = perf_counter() - start
    usage = result.to_dict()["usage"]
    tokens = usage["total_tokens"] if usage["token_usage_complete"] else "inconnus"
    print(result.run_id, result.outcome, usage["call_count"], "appel(s)", tokens, "tokens", round(elapsed, 3), "s")
    if not result.verified:
        raise RuntimeError(f"Résultat non vérifié pour {result.run_id} ({result.status})")
    print(result.output)


try:
    start = perf_counter()
    first = service.execute(spec=spec, context=context, run_id=initial_id)
    check(first, start)

    corrected = replace(spec, memory_updates=(
        MemoryUpdate("participants", str(participants[correction_id]), action="correct"),
    ))
    start = perf_counter()
    second = service.continue_run(
        source_run_id=first.run_id, run_id=correction_id,
        instruction="Recalcule avec le nouvel effectif. La capacité reste inchangée.",
        spec=corrected, context=context,
    )
    check(second, start)
finally:
    service.close()
```

Les identifiants fixes rendent cet exemple rejouable. Avec les mêmes données et le même répertoire, une nouvelle exécution relit les résultats terminés. Les compteurs enregistrés correspondent alors aux requêtes d’origine et la durée mesurée à la relecture. Pour un nouvel essai du modèle, changer `job`. Dans un serveur, créer le service au démarrage, accéder aux données métier par client et par exécution, puis appeler `close()` à l’arrêt.

## 4. Brancher le cycle de vie de l’application

| Événement dans l’application | Appel à effectuer |
|---|---|
| Nouveau dossier ou tâche indépendante | `execute()` avec un nouvel identifiant. Même avec le même parent, la mémoire démarre vide hors apports explicites. |
| Étape suivante après une exécution `completed` | `continue_run()` avec le dernier `source_run_id`, un nouvel identifiant et une consigne précise. |
| Même requête reçue deux fois | Réutiliser les identifiants et les paramètres de l’étape. Conserver la correspondance entre étape métier et `run_id` dans le stockage de l’application. |
| Reprise après interruption | `resume(spec=spec, context=context, run_id=run_id)` avec la spécification et le contexte d’origine. |
| Retour d’un outil en attente | `resume_pending_tool()` avec le `pending_id` du résultat, le contenu et le statut réel de l’outil. |

Pour conserver la mémoire, garder le même `namespace_id` par client ou projet, le même `parent_id` par dossier, le même `thread_id` éventuel et les mêmes permissions. Utiliser une révision stable pour la source externe. Une nouvelle `environment_revision` vide la mémoire héritée. Réinjecter alors les données encore valables. Une correction ordinaire utilise `action="correct"` sans changer la révision.

### Que transmettre au modèle à chaque étape ?

- Placer les faits fournis par l’application dans `memory_updates`. Utiliser des clés stables, des valeurs textuelles et `kind="constraint"` pour les contraintes. Un second `set` incompatible crée un conflit. Utiliser `MemoryUpdate("participants", action="revoke")` pour retirer une valeur.
- Transmettre seulement les changements de l’étape. Avec `replace()`, préciser `memory_updates=()` quand rien ne change et `initial_reads=[]` si les lectures précédentes ne doivent pas être répétées.
- Mettre les documents et données détaillées nécessaires à l’étape dans `spec.context` ou les lire avec un outil autorisé. Les contraintes actives de la mémoire sont prioritaires, y compris avec `pinned=False`. Si elles dépassent `memory_retrieval_limit` ou `memory_retrieval_chars` (par défaut 12 entrées et 4 000 caractères, en-tête et sérialisation compris), les deux API renvoient un échec avant l’appel au modèle. Le motif figure dans `result.error.detail`. Réduire les contraintes ou augmenter les limites dans `CoreSettings`.
- Conserver les décisions utiles avec `kind="decision"`. Une correction, un retrait ou un conflit peut écarter un résumé et les anciens messages qui contiennent aussi des informations encore utiles. Renseigner à nouveau `kind="constraint"` lorsqu’on corrige une contrainte.
- Avec `JsonFileRunStore`, sauvegarder le dossier complet de l’espace de noms. Les tâches partagent des pages de 16 faits dans `facts/`, y compris une fois terminées. Pour écrire de nouveaux instantanés autonomes, choisir `incremental=False`. Les anciens lecteurs ne reconstituent pas les états paginés.
- Utiliser `StructuredOutputContract` pour la forme de la réponse et `AcceptancePolicy` pour sa justesse. Conditionner toute suite automatique à `result.verified`. Pour mémoriser une information calculée, la faire contrôler indépendamment puis la retourner via `AcceptanceResult("accepted", memory_updates=(update,))`. Versionner le validateur lorsque ses règles changent.

## 5. Adapter le coût à la tâche

Les valeurs du test sont un profil de départ pour une réponse JSON courte avec GPT‑5.5. Ajuster l’effort de raisonnement et les plafonds au déploiement et à la taille réelle des sorties.

| Besoin | Réglage conseillé |
|---|---|
| Réponse JSON courte | `memory_action="local"`, `investigation=False`, un appel, aucune réparation. La mise à jour mémoire n’ajoute aucun appel. La génération de la réponse utilise toujours Azure. |
| Une réparation du schéma | Passer à `max_schema_repairs=1`, autoriser au moins deux appels et deux requêtes, et réserver la sortie cumulée correspondante. |
| Lectures connues à l’avance | Enregistrer uniquement les lectures indépendantes avec `registry.register(reader, independent_read=True)`. Déclarer `allowed_tools`, `initial_reads` et un `max_tool_calls` suffisant. Si une preuve fraîche est requise, vérifier les observations de cette étape dans le validateur. |
| Planification ou critique utile | Activer `investigation=True` pour cette tâche. Prévoir des appels pour le plan, les outils, la réponse, la critique et les éventuelles réparations. |
| Besoin d’une synthèse narrative | Essayer `memory_action="auto"` avec `memory_synthesis="adaptive"`. Prévoir un appel supplémentaire possible. Comparer les résultats vérifiés, les jetons et le temps avant de généraliser. |

Les appels intermédiaires des boucles d’outils et de la supervision respectent `llm_max_output_tokens`. Avec `LLMContextPolicy` en mode `enforce`, ils retiennent le plus petit plafond entre ce réglage et la réserve de sortie. Dimensionner séparément les réponses finales et la synthèse mémoire. Pour en faire bénéficier aussi les conversations, passer la politique dans `CoreSettings.llm_context_policy` ou dans leurs `RunOptions`.

Les deux API acceptent `investigation_reflection`. Avec un validateur indépendant, la conversation supervisée choisit par défaut `"adaptive"` et intervient en cas d’échec ou d’observations répétées. Sans ce validateur elle garde `"every_batch"`. Une tâche supervisée utilise `"on_stagnation"` par défaut. Choisir `"adaptive"` si des paramètres différents peuvent renvoyer les mêmes données inutiles, ou `"disabled"` pour désactiver les réflexions intermédiaires. Le contrôleur peut préserver les derniers appels pour la réponse et sa vérification. Vérifier `result.verified` même si le critique approuve le brouillon.

`LLMBudget` s’applique à une exécution et repart à chaque continuation. Pour imposer un budget par dossier, cumuler l’usage de toutes ses étapes et limiter le budget de la suivante au solde. Un plafond d’une requête fournisseur exclut les nouvelles tentatives réseau.

Lors d’une investigation conversationnelle, le plan, les réflexions, les décisions et la critique utilisent `memory_model` même avec `memory_action="local"`. Vérifier que ce déploiement est disponible. La supervision structurée utilise le modèle principal.

Si `memory_async=True` est activé pour la synthèse, le résultat immédiat exclut les coûts différés. Récupérer les rapports avec `service.wait_for_memory(timeout=60)` et comptabiliser les appels de synthèse une seule fois. La tâche suivante peut démarrer avant la fin de la synthèse. Conserver les faits essentiels dans les mises à jour explicites.

## 6. Si l’application gère aussi des conversations

Conserver `ConversationAgent`, `AgentOrchestrator` et `SessionManager` pour les échanges avec un utilisateur. Donner à chaque conversation son propre identifiant de fil stable et isoler les sessions par client. Avec les réglages ci-dessus, passer par exemple ces options à `conversation.execute_turn(..., options=options)` lorsqu’un utilisateur corrige explicitement l’effectif.

```python
from agent_core import MemoryUpdate, RunOptions

options = RunOptions.direct(
    memory_action="auto",
    memory_updates=(MemoryUpdate("participants", "32", action="correct"),),
)
```

Lorsqu’un échange déclenche une tâche autonome, l’application sélectionne les faits pertinents et les passe au premier `StructuredTaskSpec.memory_updates`. Partager le même `thread_id` ne transfère pas la mémoire conversationnelle. Dans l’autre sens, réintroduire seulement les résultats validés qui sont utiles à la conversation.

## Vérifications avant déploiement

- Vérifier le couple ressource et nom de déploiement si Azure répond 404. Vérifier également l’URL racine et la version d’API utilisées par le processus de l’application.
- Tester une correction, un rejeu, un résultat JSON valide mais faux et une nouvelle tâche indépendante. Vérifier que les dossiers restent isolés.
- Comparer par dossier le taux de résultats vérifiés, les appels, les jetons complets et la durée. Séparer les relectures des nouvelles générations. Si `token_usage_complete` est faux, indiquer un usage inconnu.

Sur le [banc d’essai Azure](performance_agentique/taches-azure.md), la chaîne de quatre tâches JSON avec catalogue est passée de 13 678 à 5 494 jetons en médiane, pour 4,95 puis 5,19 secondes. Le gain dépend du contexte répété. Voir aussi les [règles de mémoire et de reprise](memory_and_artifacts.md#autonomous-task-memory).
