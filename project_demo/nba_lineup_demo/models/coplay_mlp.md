# Standalone co-play MLP

The pair MLPs learn interaction features and pool them using normalized shared court time.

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
    teammateTime["Teammate time (s)<br/>Normalize + mask<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L68-L78' target='_blank'>Code ↗</a>"]
    opponentTime["Opponent time (s)<br/>Normalize + mask<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L68-L78' target='_blank'>Code ↗</a>"]

    subgraph fit["Co-play MLP fit"]
        project["Shared projection<br/>507 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L103-L117' target='_blank'>Code ↗</a>"]
        teammate["Teammate pair features<br/>64 → 43 (ReLU)<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L80-L88' target='_blank'>Code ↗</a>"]
        teammatePool["Shared-time pool<br/>Project 43 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L90-L107' target='_blank'>Code ↗</a>"]
        teammateAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L109-L112' target='_blank'>Code ↗</a>"]
        teammateFFN["Feed-forward<br/>32 → 64 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L33-L41' target='_blank'>Code ↗</a>"]
        teammateFFNAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L114-L120' target='_blank'>Code ↗</a>"]
        opponent["Opponent pair features<br/>64 → 43 (ReLU)<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L80-L88' target='_blank'>Code ↗</a>"]
        opponentPool["Shared-time pool<br/>Project 43 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L90-L107' target='_blank'>Code ↗</a>"]
        opponentAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L109-L112' target='_blank'>Code ↗</a>"]
        opponentFFN["Feed-forward<br/>32 → 64 → 32<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L33-L41' target='_blank'>Code ↗</a>"]
        opponentFFNAdd["Add + Norm<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay_mlp.py#L114-L120' target='_blank'>Code ↗</a>"]
        pool["Pool by minutes<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L156-L158' target='_blank'>Code ↗</a>"]
        score["Shared scorer<br/>128 → 64 → 32 → 1<br/>Score diff + bias<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/models/coplay.py#L170-L177' target='_blank'>Code ↗</a>"]
        sigmoid["Sigmoid<br/>P(home win)<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/report_replay.py#L48-L52' target='_blank'>Code ↗</a>"]

        project --> teammate --> teammatePool --> teammateAdd --> teammateFFN --> teammateFFNAdd
        project -. Skip connection .-> teammateAdd
        teammateAdd -. Skip connection .-> teammateFFNAdd
        teammateFFNAdd --> opponent --> opponentPool --> opponentAdd --> opponentFFN --> opponentFFNAdd
        teammateFFNAdd -. Skip connection .-> opponentAdd
        opponentAdd -. Skip connection .-> opponentFFNAdd
        opponentFFNAdd --> pool --> score --> sigmoid
    end

    rosters --> project
    teammateTime --> teammatePool
    opponentTime --> opponentPool
    sigmoid --> ensemble["5-fit ensemble<br/>Mean probability<br/><a href='https://github.com/valery-kyz/CS230_project/blob/main/project_demo/nba_lineup_demo/report_replay.py#L55-L57' target='_blank'>Code ↗</a>"]
```
