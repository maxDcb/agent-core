# Jetons et temps des tâches structurées avec GPT‑5.5

12 décembre 2026 · Azure OpenAI · `gpt-5.5-2026-04-24` · Effort de raisonnement `low` · Windows, Python 3.12.10

**La nouvelle mémoire réduit le volume de jetons surtout lorsqu’une chaîne de tâches reprend un contexte volumineux.** Sur le lot principal, les deux versions valident 30 exécutions sur 30. L’usage passe de 64 499 à 40 251 jetons (−37,6 %). Le temps cumulé passe de 55,00 à 55,75 s (+1,4 %). Les trois répétitions ne permettent pas de conclure à un gain général de vitesse.

[Mesures par appel](taches-azure.jsonl) · [Contrôles de synthèse](taches-azure-memoire.jsonl) · [Sonde reproductible](taches_azure.py) · [Audit du mécanisme](memoire-taches.md)

## Comparaison des deux commits

La référence est `5b39aee`. La nouvelle version est `9a53417`, en mode local par défaut. Chaque ligne donne les médianes de trois répétitions par version. Pour chaque chaîne, les quatre étapes sont additionnées avant le calcul des médianes. Les jetons comprennent les entrées et les sorties.

| Scénario | Appels par répétition | Jetons avant | Jetons après | Variation | Temps avant | Temps après | Variation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Somme de trois cellules, lectures préparées | 1 | 1 661 | 1 663 | +0,1 % | 1,566 s | 1,761 s | +12,4 % |
| Même somme avec plan et critique | 3 | 3 459 | 3 559 | +2,9 % | 6,592 s | 7,191 s | +9,1 % |
| Atelier, quatre tâches JSON | 4 | 2 719 | 2 676 | −1,6 % | 5,307 s | 4,473 s | −15,7 % |
| Atelier avec catalogue, quatre tâches JSON | 4 | 13 678 | 5 494 | −59,8 % | 4,949 s | 5,194 s | +4,9 % |

La comparaison des seules chaînes JSON donne **49 243 contre 24 511 jetons** (−50,2 %) en **30,96 contre 29,20 s** (−5,7 %) pour les six chaînes de chaque version. Les deux tests de somme sont des contrôles sans continuation. Leurs différences de durée peuvent refléter la variabilité du service et des sorties de supervision.

### Totaux et distribution du lot principal

| Mesure sur les 30 exécutions de chaque version | Avant | Après |
|---|---:|---:|
| Résultats vérifiés | 30/30 | 30/30 |
| Requêtes avec usage complet | 36/36 | 36/36 |
| Jetons en entrée | 62 380 | 37 949 |
| Dont entrée en cache | 26 496 | 6 016 |
| Entrée hors cache | 35 884 | 31 933 |
| Jetons en sortie | 2 119 | 2 302 |
| Dont raisonnement | 886 | 827 |
| Total des jetons | 64 499 | 40 251 |
| Somme des temps de réponse | 54,995 s | 55,749 s |
| Temps médian d’une exécution | 1,395 s | 1,267 s |
| p95 d’une exécution | 6,592 s | 7,191 s |

Le cache change la lecture du gain. L’entrée totale baisse de 39,2 %, l’entrée hors cache de 11,0 %. Le nombre de requêtes reste identique et la génération produit un peu plus de jetons. Il serait imprudent de convertir directement −37,6 % en réduction du prix ou de la latence. Le p95 utilise le rang supérieur, ici la 29ᵉ durée sur 30. Il dépend des investigations, qui comportent trois appels.

## Où les économies apparaissent

Le scénario avec catalogue fournit à chaque étape la même liste de 40 salles (1 831 caractères) avec leur disponibilité et leur capacité en tables. Le tableau donne les jetons d’entrée, identiques sur les trois répétitions de chaque version.

| Étape | Avant | Après |
|---|---:|---:|
| Référence de l’atelier, 24 participants, 6 places par table | 1 128 | 1 241 |
| Correction à 32 participants | 2 624 | 1 290 |
| Question indépendante, 17 + 8 | 4 112 | 1 370 |
| Référence, nombre minimal de tables et première salle disponible | 5 670 | 1 436 |

Les enregistrements explicites ajoutent 113 jetons au premier appel. À la dernière étape, le modèle reçoit 74,7 % de jetons d’entrée en moins. La nouvelle version évite de répéter tous les anciens catalogues. Les deux versions rendent la réponse exacte `BERYL-391|6|R04` à chaque répétition.

## Coût de la synthèse optionnelle

Contrôle complémentaire sur la chaîne avec catalogue, avec `9a53417` et le même modèle pour l’acteur et la mémoire. Le mode local reprend les médianes précédentes. Les deux autres lignes comportent chacune une seule chaîne et quatre réponses vérifiées.

| Mode | Appels | Jetons totaux | Dont synthèse | Temps cumulé avant retour | Avec attente des synthèses |
|---|---:|---:|---:|---:|---:|
| Local | 4 | 5 494 | 0 | 5,194 s | 5,194 s |
| Adaptatif synchrone | 6 | 7 893 | 2 314 | 12,165 s | 12,165 s |
| Adaptatif différé | 6 | 7 840 | 2 294 | 5,750 s | 10,374 s |

Le mode adaptatif traite les deux changements explicites localement, puis lance deux synthèses. En différé, les deux notes sont publiées. La sonde chronomètre chaque retour, attend le travail différé, puis lance l’étape suivante. Cette méthode permet de distinguer le délai visible du temps complet. Les appels mémoire sont comptés une seule fois.

Sur cet atelier, le mode local suffit. Une synthèse supplémentaire mérite d’être testée quand la suite du travail exige de conserver des décisions ou des observations difficiles à exprimer avec des clés explicites.

## Protocole et limites

- La sonde charge chaque paquet `agent_core` depuis une archive Git du commit indiqué. Elle utilise `AgentRunService`, le moteur natif, le magasin JSON et le journal SQLite sur disque. Les trois blocs exécutent les versions dans l’ordre avant/après, après/avant, avant/après. Le deuxième bloc inverse aussi l’ordre des scénarios. Les requêtes sont séquentielles.
- Pour les sommes, l’oracle vérifie les trois observations indépendantes de 17, 23 et 31 et leur somme 71. L’investigation ajoute un plan initial et une critique finale. Les tâches JSON imposent un schéma strict à un seul champ `answer`. La règle d’acceptation vérifie chaque objet exact sans réparation.
- Les consignes en français et les données de l’atelier sont communes. La nouvelle version reçoit aussi trois `MemoryUpdate`, puis une correction, avec les valeurs déjà présentes dans les consignes. Aucune réponse attendue ni aucun calcul ne sont fournis au modèle. Cette comparaison mesure le changement de moteur avec cette intégration. Elle ne sépare pas les contributions de chaque modification.
- Les durées de chaque `execute` et `continue_run` incluent les appels distants, les outils, la validation et la persistance. La création du service et l’extraction Git sont exclues. Les jetons proviennent de l’usage Azure. Le rapprochement avec le journal vérifie les appels synchrones. Aucun essai des tableaux n’a été écarté.
- Le lot principal et les contrôles de synthèse totalisent 68 exécutions vérifiées, 84 requêtes et 120 483 jetons. Les contrôles préalables de disponibilité sont exclus. Quatre requêtes sur la configuration initiale ont renvoyé HTTP 404 sans usage disponible. Le contrôle réussi sur la ressource retenue a utilisé 222 jetons supplémentaires.
- Ce petit échantillon synthétique mesure la consommation et la durée de ces scénarios. Le cache, la durée de génération et le réseau peuvent varier. L’effet sur des missions longues et sur la qualité métier reste à mesurer.

## Reproduction

Les commandes suivantes effectuent des appels Azure payants. Configurer les variables de processus `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` et, si nécessaire, `AZURE_OPENAI_API_VERSION`. Le déploiement doit s’appeler `gpt-5.5`. Les fichiers de destination doivent être nouveaux pour préserver les séries déjà enregistrées.

```powershell
python -m docs.performance_agentique.taches_azure --live --output artifacts/taches-azure.jsonl
python -m docs.performance_agentique.taches_azure --live --memory --output artifacts/taches-azure-memoire.jsonl
```
