"""Render the player input taxonomy from the checked-in feature mapping.

Run from any directory with the project's Matplotlib dependency installed:
    python project/docs/diagrams/render_player_features.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

# Keep rendering headless, including in a fresh checkout or restricted workspace.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs230-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "cs230-render-cache"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WIDTH, HEIGHT = 1700, 1010
INK = "#20252b"
MUTED = "#5c6470"
LINE = "#d5d9de"

# Each example points to exact selected columns, rather than inferred abilities.
EXAMPLES = {
    "scoring": [
        ("Points per 100 possessions", ["base_p100_PTS"]),
        ("True shooting efficiency", ["advanced_TS_PCT"]),
        ("Drive scoring & finishing", ["track_drives_DRIVE_PTS", "track_drives_DRIVE_FG_PCT"]),
        ("Paint, post & elbow scoring", ["misc_PTS_PAINT", "track_posttouch_POST_TOUCH_PTS", "track_elbowtouch_ELBOW_TOUCH_PTS"]),
        ("Free throws: attempts & accuracy", ["base_pg_FTA", "base_pg_FT_PCT"]),
        ("Scoring off turnovers / fast breaks", ["misc_PTS_OFF_TOV", "misc_PTS_FB"]),
    ],
    "shooting": [
        ("Three-point attempts & accuracy", ["base_pg_FG3A", "base_pg_FG3_PCT"]),
        ("Catch-and-shoot production", ["track_catchshoot_CATCH_SHOOT_PTS"]),
        ("Pull-up shooting efficiency", ["track_pullupshot_PULL_UP_EFG_PCT"]),
        ("Accuracy by shot location", ["shotloc_SHOT_CORNER_3_FG_PCT"]),
        ("Open / contested shooting", ["ptshot_wide_open_FG3_PCT", "ptshot_very_tight_FG_PCT"]),
        ("Shooting after different dribble counts", ["ptshot_0_dribbles_FG_PCT", "ptshot_7plus_dribbles_FG_PCT"]),
    ],
    "playmaking": [
        ("Assists & assist percentage", ["base_pg_AST", "advanced_AST_PCT"]),
        ("Assist-to-turnover ratio", ["advanced_AST_TO"]),
        ("Potential assists / points created", ["track_passing_POTENTIAL_AST", "track_passing_AST_POINTS_CREATED"]),
        ("Touches & time on the ball", ["track_possessions_TOUCHES", "track_possessions_TIME_OF_POSS"]),
        ("Drive passes & assists", ["track_drives_DRIVE_PASSES", "track_drives_DRIVE_AST"]),
        ("Turnovers & drive turnover rate", ["base_pg_TOV", "track_drives_DRIVE_TOV_PCT"]),
    ],
    "rebounding": [
        ("Offensive / defensive rebounds", ["base_pg_OREB", "base_pg_DREB"]),
        ("Offensive / defensive rebound rates", ["advanced_OREB_PCT", "advanced_DREB_PCT"]),
        ("Contested rebounds", ["track_rebounding_REB_CONTEST"]),
        ("Rebound chances", ["track_rebounding_REB_CHANCES"]),
        ("Rebound chance conversion", ["track_rebounding_REB_CHANCE_PCT"]),
        ("Box-outs & own rebounds after box-outs", ["hustle_BOX_OUTS", "hustle_BOX_OUT_PLAYER_REBS"]),
    ],
    "defense": [
        ("Steals & blocks", ["base_p100_STL", "base_p100_BLK"]),
        ("Opponent FG% at the rim", ["track_defense_DEF_RIM_FG_PCT"]),
        ("Opponent shooting vs. usual accuracy", ["ptdef_overall_PCT_PLUSMINUS"]),
        ("Contested shots", ["hustle_CONTESTED_SHOTS"]),
        ("Deflections & charges drawn", ["hustle_DEFLECTIONS", "hustle_CHARGES_DRAWN"]),
        ("Opponent scoring by situation", ["defense_OPP_PTS_PAINT", "defense_OPP_PTS_FB"]),
    ],
    "movement": [
        ("Average offensive speed", ["track_speeddistance_AVG_SPEED_OFF"]),
        ("Average defensive speed", ["track_speeddistance_AVG_SPEED_DEF"]),
        ("Distance covered on offense", ["track_speeddistance_DIST_MILES_OFF"]),
        ("Distance covered on defense", ["track_speeddistance_DIST_MILES_DEF"]),
        ("Offensive / defensive loose-ball recoveries", ["hustle_OFF_LOOSE_BALLS_RECOVERED", "hustle_DEF_LOOSE_BALLS_RECOVERED"]),
        ("Loose-ball recovery shares", ["hustle_PCT_LOOSE_BALLS_RECOVERED_OFF", "hustle_PCT_LOOSE_BALLS_RECOVERED_DEF"]),
    ],
    "synergy": [
        ("Secondary assists", ["track_passing_SECONDARY_AST"]),
        ("Screen assists & points", ["hustle_SCREEN_ASSISTS", "hustle_SCREEN_AST_PTS"]),
        ("Assisted scoring share", ["scoring_PCT_AST_FGM"]),
        ("Passes made / received", ["track_passing_PASSES_MADE", "track_passing_PASSES_RECEIVED"]),
        ("Box-outs leading to team rebounds", ["hustle_BOX_OUT_PLAYER_TEAM_REBS", "hustle_PCT_BOX_OUTS_TEAM_REB"]),
    ],
    "context": [
        ("Age, height & weight", ["base_pg_AGE", "bio_PLAYER_HEIGHT_INCHES", "bio_PLAYER_WEIGHT"]),
        ("Position & usage", ["POSITION_G", "POSITION_F", "POSITION_C", "usage_USG_PCT"]),
        ("Games & minutes", ["base_pg_GP", "base_pg_MIN"]),
        ("Pace & possessions", ["advanced_PACE", "advanced_POSS"]),
        ("Ratings & plus-minus", ["advanced_NET_RATING", "base_pg_PLUS_MINUS"]),
        ("Profile availability & missingness", ["has_season_profile", "season_stats_missing_fraction"]),
    ],
}


def load_groups():
    plan = json.loads((PROJECT / "data/feature_plan.json").read_text())
    taxonomy = json.loads((HERE / "player_feature_groups.json").read_text())
    groups = {group["id"]: group for group in taxonomy["groups"]}
    expected = set(EXAMPLES)
    if len(groups) != len(taxonomy["groups"]) or set(groups) != expected:
        raise ValueError("Expected exactly seven capability groups and supporting context")
    names = plan["feature_names"]
    assigned = [name for group in groups.values() for name in group["features"]]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(names):
        raise ValueError("Every selected feature must occur in exactly one primary group")
    for group_id, examples in EXAMPLES.items():
        for label, fields in examples:
            if not set(fields) <= set(groups[group_id]["features"]):
                raise ValueError(f"Example disagrees with feature mapping: {group_id}: {label}")
    return groups, len(names)


def draw(groups, feature_count):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def text(x, y, value, size=12, color=INK, weight="normal", **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                       va="center", **kwargs)

    def rule(y):
        ax.plot((64, WIDTH - 64), (y, y), color=LINE, lw=0.8)

    text(64, 62, "Player input feature groups", 25, weight="bold")
    text(64, 108, f"{feature_count} existing player inputs · Whole-game and stint models", 12.3, MUTED)
    rule(150)
    text(64, 174, "Group", 11.5, weight="bold")
    text(540, 174, "Inputs", 11.5, weight="bold", ha="right")
    text(610, 174, "Existing features and properties", 11.5, weight="bold")
    rule(196)

    # All eight groups use the same row height, typography and column layout.
    rows = [
        ("scoring", "Scoring & finishing"),
        ("shooting", "Shooting & spacing"),
        ("playmaking", "Playmaking & ball control"),
        ("rebounding", "Rebounding"),
        ("defense", "Defense & disruption"),
        ("movement", "Movement & hustle"),
        ("synergy", "Synergy & off-ball support"),
        ("context", "Profile & data quality"),
    ]
    for index, (group_id, title) in enumerate(rows):
        y = 196 + index * 90
        text(64, y + 45, title, 13.5, weight="bold")
        text(540, y + 45, str(len(groups[group_id]["features"])), 13, ha="right")
        for i, (label, _) in enumerate(EXAMPLES[group_id]):
            column, row = divmod(i, 3)
            text((610, 1125)[column], y + 22 + 23 * row, label, 11.3)
        rule(y + 90)

    text(64, 956, "Counts refer to selected columns; every input belongs to one group. Properties list representative existing features.", 9.8, MUTED)
    text(64, 984, "Source: data/feature_plan.json · One player, season and phase per profile", 9.8, MUTED)

    # Check label overlaps and figure boundaries before export, including after
    # future source edits. The rendered PNG is also suitable for visual review.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for label in ax.texts:
        extent = label.get_window_extent(renderer)
        if (extent.x0 < -1 or extent.x1 > fig.bbox.width + 1
                or extent.y0 < -1 or extent.y1 > fig.bbox.height + 1):
            raise ValueError(f"Text extends outside the figure: {label.get_text()}")
        for other, bounds in labels:
            if extent.overlaps(bounds):
                raise ValueError(f"Overlapping labels: {label.get_text()} / {other.get_text()}")
        labels.append((label, extent))

    base = HERE / "player_input_features"
    fig.savefig(base.with_suffix(".svg"), metadata={"Title": "NBA player input feature groups", "Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=180, metadata={"Title": "NBA player input feature groups"})
    plt.close(fig)
    print(f"Rendered {base.name}.svg and .png ({feature_count} inputs)")
    print("Group counts:", {group_id: len(group["features"]) for group_id, group in groups.items()})


if __name__ == "__main__":
    draw(*load_groups())
