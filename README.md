# NBA Lineup Demo

The models use Keras and the TensorFlow backend.
Trained models are exported in the native `.keras` format to
[`project_demo/reproduction/models/`](project_demo/reproduction/models/), including Ridge and two five-fit ensembles.
The demo loads saved models for inference without retraining.

## Quick start

Run from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r project_demo/requirements.txt
```

## Compare the three models

```bash
# first run can take 15-30 sec
PYTHONPATH=project_demo python -m nba_lineup_demo.report_replay --game-id 0022600115
```

Choose a game ID from the [list](project_demo/reproduction/examples/answers.csv).

## Model architecture

```mermaid
---
config:
  flowchart:
    wrappingWidth: 240
    rankSpacing: 28
    nodeSpacing: 30
    padding: 10
    useMaxWidth: true
---
flowchart TD
    rosters["Both rosters<br/>Profiles + minute shares<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/ridge.py#L116-L123' target='_blank'>Code ↗</a>"]
    teammateTime["Teammate time (s)<br/>Log prior + mask<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L137-L151' target='_blank'>Code ↗</a>"]
    opponentTime["Opponent time (s)<br/>Log prior + mask<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L137-L151' target='_blank'>Code ↗</a>"]

    subgraph fit["Ridge + attention fit"]
        ridge["Frozen Ridge<br/>Minute-weighted<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/ridge.py#L89-L113' target='_blank'>Code ↗</a>"]
        project["Shared projection<br/>507 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L103-L117' target='_blank'>Code ↗</a>"]
        teammate["Teammate self-attention<br/>4 heads × 8<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L153-L186' target='_blank'>Code ↗</a>"]
        teammateAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L188-L189' target='_blank'>Code ↗</a>"]
        teammateFFN["Feed-forward<br/>32 → 64 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L73-L81' target='_blank'>Code ↗</a>"]
        teammateFFNAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L191-L197' target='_blank'>Code ↗</a>"]
        opponent["Opponent cross-attention<br/>4 heads × 8<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L153-L186' target='_blank'>Code ↗</a>"]
        opponentAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L188-L189' target='_blank'>Code ↗</a>"]
        opponentFFN["Feed-forward<br/>32 → 64 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L73-L81' target='_blank'>Code ↗</a>"]
        opponentFFNAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/attention.py#L191-L197' target='_blank'>Code ↗</a>"]
        pool["Pool by minutes<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L156-L158' target='_blank'>Code ↗</a>"]
        score["Shared scorer<br/>128 → 64 → 32 → 1<br/>Score diff + bias<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L170-L177' target='_blank'>Code ↗</a>"]
        add["Ridge + correction<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L243-L257' target='_blank'>Code ↗</a>"]
        sigmoid["Sigmoid<br/>P(home win)<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/report_replay.py#L48-L52' target='_blank'>Code ↗</a>"]

        project --> teammate --> teammateAdd --> teammateFFN --> teammateFFNAdd
        project -. Skip connection .-> teammateAdd
        teammateAdd -. Skip connection .-> teammateFFNAdd
        teammateFFNAdd --> opponent --> opponentAdd --> opponentFFN --> opponentFFNAdd
        teammateFFNAdd -. Skip connection .-> opponentAdd
        opponentAdd -. Skip connection .-> opponentFFNAdd
        opponentFFNAdd --> pool --> score --> add
        ridge --> add --> sigmoid
    end

    rosters --> ridge
    rosters --> project
    teammateTime --> teammate
    opponentTime --> opponent
    sigmoid --> ensemble["5-fit ensemble<br/>Mean probability<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/report_replay.py#L55-L57' target='_blank'>Code ↗</a>"]
```

See also the [standalone co-play MLP architecture](project_demo/nba_lineup_demo/models/coplay_mlp.md).

## Key equations

### Frozen Ridge baseline

Let $`H`$ and $`A`$ be the home and away player profiles averaged by minutes played.
Ridge predicts the point margin and scales it into a win logit.

```math
\widehat{m} = \beta_0 + \beta^\top(H-A), \qquad
z_{\mathrm{Ridge}} = s\,\widehat{m}
```

### Co-play attention

For each head, $`Q`$, $`K`$ and $`V`$ are the query, key and value matrices, and $`C`$ contains shared court time.

```math
W = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{8}} + \log C\right), \qquad
Z = WV
```

Softmax normalizes each row over eligible players, excluding padding and pairs with zero shared time. The resulting weights combine player information into contextual vectors.

### Matchup correction and ensemble

After attention and minute-weighted pooling, $`u`$ and $`v`$ are the home and away team vectors. A shared scorer evaluates both team orders to estimate the matchup correction.

```math
\begin{aligned}
\Delta &= g(u,v)-g(v,u)+b \\
p &= \sigma(z_{\mathrm{Ridge}}+\Delta) \\
\bar{p} &= \mathrm{mean}(p_1,\ldots,p_5)
\end{aligned}
```

The learned home bias is $`b`$. Each correction starts at zero and trains with binary cross-entropy while Ridge stays fixed. The ensemble predicts a home win when $`\bar{p}>0.5`$.

See the implementation in [Ridge](project_demo/nba_lineup_demo/models/ridge.py), [co-play attention](project_demo/nba_lineup_demo/models/attention.py), and the [combined model](project_demo/nba_lineup_demo/models/coplay.py).

## Folders

- [Package](project_demo/nba_lineup_demo/README.md) — demo inference
- [Models](project_demo/nba_lineup_demo/models/README.md) — Ridge, attention, and co-play MLP

