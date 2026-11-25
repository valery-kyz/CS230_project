# Additive and matchup architectures

These diagrams describe the current curated-feature experiments in
[`model.py`](model.py) and the imported
[`StintMLP`](../stints_unfiltered_bce/network.py). `F` is the player-feature
count: 120, 180, or 507. Each stint contains five home and five away players.
The batch dimension is omitted below. All player-network weights are shared
across the ten players. The curated runs use dropout zero.

## Nonlinear additive

Each player is scored independently. The same network is shown twice to make
the two team branches clear; these are not separate parameter sets.

```mermaid
flowchart TD
    homeInput["Home players: 5 × F"] --> homeEncoder["Shared player encoder: F → 64 ReLU → 32 ReLU"]
    awayInput["Away players: 5 × F"] --> awayEncoder["Shared player encoder: F → 64 ReLU → 32 ReLU"]
    homeEncoder --> homeScores["Shared linear layer: 32 → 1 per player"]
    awayEncoder --> awayScores["Shared linear layer: 32 → 1 per player"]
    homeScores --> homeMean["Mean of 5 home scores: scalar H"]
    awayScores --> awayMean["Mean of 5 away scores: scalar A"]
    homeMean --> logit["Logit = H − A + learned home bias"]
    awayMean --> logit
    logit -.-> output["Inference sigmoid: outcome score 0–1"]
    classDef player fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef pooling fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d
    class homeEncoder,awayEncoder,homeScores,awayScores player
    class homeMean,awayMean pooling
    class logit,output result
```

For player features `x_i`, the shared player score is

```text
s(x_i) = Linear32→1(ReLU(Linear64→32(ReLU(LinearF→64(x_i)))))
logit = mean_home s(x_i) − mean_away s(x_i) + home_bias
```

The final player-scoring layer has no bias. The two encoder layers have biases.
This network can learn nonlinear combinations of one player's features. That
player's score is independent of the other nine players; team combination is
strictly additive.

## Matchup MLP

Players remain 32D until team pooling. The two contexts are scored by the
same head, shown twice below because it is called in both team orders.

```mermaid
flowchart TD
    homeInput["Home players: 5 × F"] --> homeEncoder["Shared player encoder: F → 64 ReLU → 32 ReLU"]
    awayInput["Away players: 5 × F"] --> awayEncoder["Shared player encoder: F → 64 ReLU → 32 ReLU"]
    homeEncoder --> homeMean["Mean of 5 player vectors: H in 32D"]
    awayEncoder --> awayMean["Mean of 5 player vectors: A in 32D"]
    homeMean --> forwardContext["Forward context: concat H, A, H−A, H⊙A = 128D"]
    awayMean --> forwardContext
    homeMean --> reverseContext["Reverse context: concat A, H, A−H, A⊙H = 128D"]
    awayMean --> reverseContext
    forwardContext --> forwardScore["Shared head: 128 → 64 ReLU → 32 ReLU → 1"]
    reverseContext --> reverseScore["Shared head: 128 → 64 ReLU → 32 ReLU → 1"]
    forwardScore --> logit["Logit = forward score − reverse score + learned home bias"]
    reverseScore --> logit
    logit -.-> output["Inference sigmoid: outcome score 0–1"]
    classDef player fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef pooling fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef matchup fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d
    class homeEncoder,awayEncoder player
    class homeMean,awayMean pooling
    class forwardContext,reverseContext,forwardScore,reverseScore matchup
    class logit,output result
```

`⊙` means elementwise multiplication. The shared encoder creates `h_i` in 32D:

```text
H = mean_home h_i
A = mean_away h_i
pair(H,A) = concat(H, A, H−A, H⊙A)
logit = head(pair(H,A)) − head(pair(A,H)) + home_bias
```

The head can learn nonlinear lineup/opponent dependencies through the pooled
vectors. There is no explicit evaluation of every player pair. Its capacity to
express interactions does not establish that it learns useful synergy.

## Shared training and inference meaning

- Both implementations return a logit. Training applies BCEWithLogitsLoss
  directly to it; the dotted sigmoid branch illustrates inference conversion.
- Targets are stint home outcome credit: win=1, tie=0.5, loss=0. The sigmoid
  estimates expected outcome credit, corresponding to P(home outscores away)
  plus half P(tie), rather than a standalone probability of winning.
- These current models contain no player-ID embeddings, team embeddings,
  attention, or vector-quantization step. Their 32D states are computed from
  the supplied player statistics.
- Whole-game splitting keeps a game's stints in one data partition. The
  prediction target remains the individual stint outcome.
