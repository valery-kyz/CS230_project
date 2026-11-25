"""Freeze domain-balanced player-feature sets using chronological training inputs.

No stint outcomes, dev data, test data, or fitted-model importances enter this
selection. Each retained column keeps the existing train-only preprocessing.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from project.download.catalog import correct_feature_descriptor


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent/"stints_game_split_vq32/data"
OUTPUT = HERE/"selection"
KEYS = ["season","season_type","player_id"]
CANONICAL = {"base_pg_AGE","base_pg_GP","base_pg_MIN"}
RESERVED = ["bio_PLAYER_HEIGHT_INCHES","bio_PLAYER_WEIGHT","base_pg_AGE",
            "POSITION_G","POSITION_F","POSITION_C","track_speeddistance_AVG_SPEED_OFF",
            "track_speeddistance_AVG_SPEED_DEF","base_pg_GP","base_pg_MIN",
            "has_season_profile","season_stats_missing_fraction"]

PRIORITY = [
    "hustle_SCREEN_ASSISTS","track_passing_POTENTIAL_AST","track_passing_SECONDARY_AST","track_possessions_TOUCHES",
    "track_catchshoot_CATCH_SHOOT_FG3A","track_catchshoot_CATCH_SHOOT_FG3_PCT",
    "track_drives_DRIVES","track_drives_DRIVE_PASSES_PCT","track_drives_DRIVE_AST_PCT",
    "track_passing_AST_TO_PASS_PCT","track_possessions_AVG_SEC_PER_TOUCH","track_possessions_AVG_DRIB_PER_TOUCH",
    "track_defense_DEF_RIM_FGA","track_defense_DEF_RIM_FG_PCT",
    "hustle_OFF_BOXOUTS","hustle_DEF_BOXOUTS","hustle_DEFLECTIONS",
    "hustle_CONTESTED_SHOTS_2PT","hustle_CONTESTED_SHOTS_3PT",
    "track_rebounding_OREB_CHANCES","track_rebounding_DREB_CHANCES",
    "track_rebounding_OREB_CONTEST_PCT","track_rebounding_DREB_CONTEST_PCT",
    "track_rebounding_OREB_CHANCE_DEFER","track_rebounding_DREB_CHANCE_DEFER",
    "track_rebounding_AVG_OREB_DIST","track_rebounding_AVG_DREB_DIST",
    "base_p100_PTS","base_p100_AST","base_p100_TOV","base_p100_OREB","base_p100_DREB",
    "base_p100_STL","base_p100_BLK","base_p100_PF","base_p100_PFD","base_p100_BLKA",
    "base_p100_FGA","base_p100_FG3A","base_p100_FTA","base_pg_FG_PCT","base_pg_FG3_PCT","base_pg_FT_PCT",
    "advanced_TS_PCT","advanced_EFG_PCT","advanced_USG_PCT","advanced_AST_PCT",
    "advanced_OREB_PCT","advanced_DREB_PCT","advanced_TM_TOV_PCT",
    "scoring_PCT_AST_2PM","scoring_PCT_AST_3PM","scoring_PCT_PTS_PAINT",
    "scoring_PCT_PTS_2PT_MR","scoring_PCT_PTS_FB","scoring_PCT_PTS_FT",
    "shotloc_SHOT_CORNER_3_FGA","shotloc_SHOT_CORNER_3_FG_PCT",
    "shotloc_SHOT_ABOVE_THE_BREAK_3_FGA","shotloc_SHOT_ABOVE_THE_BREAK_3_FG_PCT",
    "shotloc_SHOT_RESTRICTED_AREA_FGA","shotloc_SHOT_RESTRICTED_AREA_FG_PCT",
    "shotloc_SHOT_IN_THE_PAINT_NON_RA_FGA","shotloc_SHOT_IN_THE_PAINT_NON_RA_FG_PCT",
    "shotloc_SHOT_MID_RANGE_FGA","shotloc_SHOT_MID_RANGE_FG_PCT",
    "track_pullupshot_PULL_UP_FG3A","track_pullupshot_PULL_UP_FG3_PCT",
    "track_pullupshot_PULL_UP_FGA","track_pullupshot_PULL_UP_FG_PCT",
    "track_passing_PASSES_MADE","track_passing_PASSES_RECEIVED","track_passing_FT_AST",
    "track_possessions_TIME_OF_POSS","track_possessions_FRONT_CT_TOUCHES","track_possessions_PTS_PER_TOUCH",
    "track_possessions_ELBOW_TOUCHES","track_possessions_POST_TOUCHES","track_possessions_PAINT_TOUCHES",
    "track_possessions_PTS_PER_ELBOW_TOUCH","track_possessions_PTS_PER_POST_TOUCH","track_possessions_PTS_PER_PAINT_TOUCH",
    "track_painttouch_PAINT_TOUCH_PASSES_PCT","track_posttouch_POST_TOUCH_PASSES_PCT","track_elbowtouch_ELBOW_TOUCH_PASSES_PCT",
    "track_drives_DRIVE_FG_PCT","track_drives_DRIVE_FT_PCT","track_drives_DRIVE_TOV_PCT","track_drives_DRIVE_PF_PCT",
    "ptdef_3_pointers_FREQ","ptdef_3_pointers_FG3_PCT","ptdef_3_pointers_NS_FG3_PCT",
    "ptdef_less_than_6ft_FREQ","ptdef_less_than_6ft_LT_06_PCT","ptdef_less_than_6ft_NS_LT_06_PCT",
    "ptdef_greater_than_15ft_FREQ","ptdef_greater_than_15ft_GT_15_PCT","ptdef_greater_than_15ft_NS_GT_15_PCT",
    "ptshot_0_dribbles_FGA_FREQUENCY","ptshot_3_6_dribbles_FGA_FREQUENCY",
    "ptshot_open_FGA_FREQUENCY","ptshot_wide_open_FGA_FREQUENCY","ptshot_tight_FGA_FREQUENCY",
    "ptshot_open_FG3_PCT","ptshot_wide_open_FG3_PCT","ptshot_tight_FG3_PCT",
    "hustle_CHARGES_DRAWN","hustle_OFF_LOOSE_BALLS_RECOVERED","hustle_DEF_LOOSE_BALLS_RECOVERED",
    "hustle_BOX_OUT_PLAYER_TEAM_REBS","hustle_BOX_OUT_PLAYER_REBS","hustle_PCT_BOX_OUTS_TEAM_REB","hustle_PCT_BOX_OUTS_REB",
    "advanced_OFF_RATING","advanced_DEF_RATING","advanced_PIE","advanced_PACE",
]

DOMAIN_DESCRIPTIONS = {
    "physical_movement":("Body size, age, position and observed movement proxies", "Size/movement balance and matchup coverage; average movement is not maximum speed, agility, strength or vertical reach."),
    "exposure_missingness":("Prior-season exposure and feature availability", "Reliability/context information for the other traits; not a basketball skill or a synergy measurement."),
    "scoring_efficiency":("Individual scoring volume and scoring efficiency", "Finishing/scoring demand and efficiency may complement passing, spacing and defensive roles."),
    "creation_passing":("Ball handling, touches, passing and creation", "Creator/receiver and handler/screener complementarity cues; observed passing is not a direct measure of pair synergy."),
    "spacing_shot_style":("Shot location, off-ball shooting and shot-creation style", "Spacing, catch-and-shoot and self-created-shot traits may complement rim pressure and playmaking."),
    "rim_pressure_finishing":("Driving, rim pressure and contact finishing", "Rim pressure may complement perimeter spacing and passing outlets."),
    "touch_finishing":("Paint, post and elbow touches and their outcomes", "Interior-touch allocation and passing-versus-finishing tendencies may complement perimeter roles."),
    "rebounding":("Offensive/defensive rebounding and box-out roles", "Contest, box-out and rebound-conversion roles can provide different complementary tasks."),
    "defense":("Defensive activity, rim defense and defended-shot context", "Rim/perimeter coverage and activity cues; tracking percentages include opponent and assignment context."),
    "screening_hustle":("Screening and non-box-score activity", "Screening and ball-recovery tendencies may complement creators and finishers."),
    "performance_context":("On-court performance and team-relative role summaries", "Contextual performance/role indicators; these are not isolated individual abilities or causal player effects."),
}


def read_json(path):return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def domain(name,info):
    family,metric = info.get("family","derived"),info.get("metric",name)
    if name in CANONICAL-{"base_pg_AGE"} or family=="derived":return "exposure_missingness"
    if family in {"bio","position_g","position_f","position_c","track_speeddistance"} or metric=="AGE":return "physical_movement"
    if "REB" in metric or "BOX_OUT" in metric or "BOXOUT" in metric:return "rebounding"
    if family.startswith("ptdef") or family in {"defense","track_defense"} or metric in {"STL","BLK","BLKA","PF","CONTESTED_SHOTS","CONTESTED_SHOTS_2PT","CONTESTED_SHOTS_3PT","DEFLECTIONS","CHARGES_DRAWN"}:return "defense"
    if family=="hustle":return "screening_hustle"
    if family=="track_drives" or metric=="PFD":return "rim_pressure_finishing"
    if family in {"track_elbowtouch","track_posttouch","track_painttouch"}:return "touch_finishing"
    if family=="track_possessions" and any(x in metric for x in ("ELBOW","PAINT","POST")):return "touch_finishing"
    if family in {"track_passing","track_possessions"} or metric in {"AST","TOV","AST_PCT","AST_RATIO","AST_TO","TM_TOV_PCT","E_TOV_PCT"}:return "creation_passing"
    if family.startswith("ptshot") or family in {"shotloc","track_catchshoot","track_pullupshot","track_efficiency","scoring"}:return "spacing_shot_style"
    if family in {"usage","advanced","misc"} and metric not in {"TS_PCT","EFG_PCT"}:return "performance_context"
    return "scoring_efficiency"


def semantic_exclusion(name,info):
    family,metric = info.get("family","derived"),info.get("metric",name)
    if metric in {"AGE","GP","G","MIN"} and name not in CANONICAL:return "Repeated age/game/minute exposure; canonical base_pg columns retained."
    if family=="base_pg" and metric not in {"AGE","GP","MIN","FG_PCT","FG3_PCT","FT_PCT"}:return "Per-game box-score volume; prefer the existing per-100-possession version plus one minutes context."
    if family=="base_p100" and metric in {"FGM","FG3M","FTM","REB"}:return "Made-shot or total-rebound aggregate; prefer attempts/accuracy or separate offensive/defensive rebounds."
    if family=="advanced" and (metric.startswith(("E_","sp_work_")) or metric in {"NET_RATING","PACE_PER40","POSS","FGM","FGA","AST_RATIO","AST_TO","REB_PCT"}):return "Estimated/alternate-scale or derived aggregate overlapping canonical advanced/performance measures."
    if family=="usage" and metric=="USG_PCT":return "Usage-percentage alias; canonical advanced_USG_PCT retained."
    if family=="track_efficiency":return "Aggregate alias of dedicated shooting or advanced-efficiency sources."
    if family=="track_speeddistance" and metric in {"DIST_FEET","DIST_MILES","AVG_SPEED"}:return "Unit conversion or overall aggregate; prefer offense/defense movement components."
    if family=="scoring" and (metric.startswith("PCT_UAST") or metric in {"PCT_FGA_2PT","PCT_PTS_2PT","PCT_AST_FGM"}):return "Deterministic complement or overall aggregate; retain a directional assisted/share component."
    if family=="track_rebounding" and (metric.startswith(("REB","AVG_REB")) or metric in {"OREB","DREB","OREB_CONTEST","OREB_UNCONTEST","DREB_CONTEST","DREB_UNCONTEST","OREB_CHANCE_PCT","DREB_CHANCE_PCT"}):return "Rebound aggregate/counter; prefer offensive/defensive opportunities, adjusted conversion, contest share, deferrals and distance."
    if family=="hustle" and metric in {"SCREEN_AST_PTS","LOOSE_BALLS_RECOVERED","PCT_LOOSE_BALLS_RECOVERED_DEF","BOX_OUTS","PCT_BOX_OUTS_DEF","CONTESTED_SHOTS"}:return "Near-alias, total or complementary share of a retained screening/recovery/box-out/contest component."
    if family=="track_defense" and metric in {"STL","BLK","DREB","DEF_RIM_FGM"}:return "Repeated box-score counter or made-shot numerator; prefer possession-adjusted defense and rim attempts/accuracy."
    if name=="track_possessions_TIME_OF_POSS":return "Total possession-time aggregate; retain touches and seconds per touch."
    if family=="shotloc" and any(x in metric for x in ("LEFT_CORNER","RIGHT_CORNER","BACKCOURT")):return "Prefer the more reliable combined corner measure; backcourt attempts are sparse and low-value for player style."
    if family=="ptshot_all":return "Unfiltered shooting aggregate overlapping canonical shooting volume/accuracy."
    if family.startswith("ptdef") and (metric in {"PLUSMINUS","PCT_PLUSMINUS","D_FGM","FG3M","FG2M","FGM_LT_06","FGM_LT_10","FGM_GT_15"}):return "Made-shot or allowed-minus-normal derived summary; retain attempts and accuracy/context components."
    if family=="ptdef_2_pointers" and metric=="FREQ":return "Two-point defended-attempt frequency complements the three-point frequency."
    if family.startswith("ptshot") and metric in {"FGM","FG2M","FG3M","FG2A_FREQUENCY"}:return "Made-shot or complementary two/three-point frequency; prefer attempts, accuracy and one frequency direction."
    if family in {"track_catchshoot","track_pullupshot"} and metric.endswith(("FGM","FG3M","PTS")):return "Made-shot/point aggregate overlapping dedicated attempts and efficiency."
    return None


def opportunity(name,info,source,metadata=None):
    """Approximate annual event counts; rounded per-game counts are not exact."""
    family,metric = info.get("family","derived"),info.get("metric",name)
    denominator = None
    replacements = (("FG3_PCT","FG3A"),("FG2_PCT","FG2A"),("FT_PCT","FTA"),("EFG_PCT","FGA"),("FG_PCT","FGA"))
    for suffix,replacement in replacements:
        if metric.endswith(suffix):
            candidate = name[:-len(suffix)]+replacement
            if candidate in source:denominator=candidate
            break
    if family=="shotloc" and metric.endswith("FG_PCT"):denominator=name[:-6]+"FGA"
    if family.startswith("ptdef"):
        for a,b in (("LT_06_PCT","FGA_LT_06"),("LT_10_PCT","FGA_LT_10"),("GT_15_PCT","FGA_GT_15"),("D_FG_PCT","D_FGA")):
            if metric==a:denominator=family+"_"+b
    if family=="track_drives" and metric.endswith("_PCT") and denominator is None:denominator="track_drives_DRIVES"
    for prefix,base in (("track_elbowtouch","ELBOW_TOUCHES"),("track_posttouch","POST_TOUCHES"),("track_painttouch","PAINT_TOUCHES")):
        if family==prefix and metric.endswith("_PCT") and denominator is None:denominator="track_possessions_"+base
    if family=="hustle" and metric.startswith("PCT_BOX_OUTS"):denominator="hustle_BOX_OUTS"
    if family=="hustle" and metric.startswith("PCT_LOOSE_BALLS"):denominator="hustle_LOOSE_BALLS_RECOVERED"
    if family.startswith("ptshot") and metric.endswith("FREQUENCY"):denominator="ptshot_all_FGA"
    if family=="track_rebounding":
        for side in ("OREB","DREB"):
            if metric==side+"_CONTEST_PCT":denominator=family+"_"+side
            if metric==side+"_CHANCE_PCT":denominator=family+"_"+side+"_CHANCES"
            if metric==side+"_CHANCE_PCT_ADJ":
                chances=family+"_"+side+"_CHANCES"
                deferred=family+"_"+side+"_CHANCE_DEFER"
                games=info.get("exposure_games_column","base_pg_GP")
                if all(column in source for column in (chances,deferred,games)):
                    values=(pd.to_numeric(source[chances],errors="coerce").to_numpy(float)-pd.to_numeric(source[deferred],errors="coerce").to_numpy(float))*pd.to_numeric(source[games],errors="coerce").to_numpy(float)
                    values[values<0]=np.nan
                    return values,"("+chances+" − "+deferred+") × "+games+" (approximate annual non-deferred chances)"
    if denominator not in source:return None,None
    denominator_info=(metadata or {}).get(denominator,{})
    values=pd.to_numeric(source[denominator],errors="coerce").to_numpy(float)
    if denominator_info.get("unit")=="count" or denominator_info.get("per_mode")=="Totals":
        return values,denominator+" (source already reports an annual count)"
    if denominator_info.get("unit") not in {"per_game",None}:
        return None,None
    games = denominator_info.get("exposure_games_column",info.get("exposure_games_column","base_pg_GP"))
    if games not in source:games="base_pg_GP"
    values = values*pd.to_numeric(source[games],errors="coerce").to_numpy(float)
    return values,denominator+" × "+games+" (approximate annual count from rounded per-game source)"


WORDS = {"AGE":"Age","GP":"Games played","MIN":"Minutes per game","PTS":"Points","FGA":"Field-goal attempts","FGM":"Field goals made","FG3A":"Three-point attempts","FG3M":"Three-pointers made","FTA":"Free-throw attempts","FTM":"Free throws made","OREB":"Offensive rebounds","DREB":"Defensive rebounds","REB":"Total rebounds","AST":"Assists","TOV":"Turnovers","STL":"Steals","BLK":"Blocks","BLKA":"Shots blocked against the player","PF":"Personal fouls","PFD":"Fouls drawn","FG_PCT":"Field-goal accuracy","FG3_PCT":"Three-point accuracy","FG2_PCT":"Two-point accuracy","FT_PCT":"Free-throw accuracy","USG_PCT":"Usage percentage","TS_PCT":"True-shooting percentage","EFG_PCT":"Effective field-goal percentage","OFF_RATING":"On-court offensive rating","DEF_RATING":"On-court defensive rating","PIE":"Player Impact Estimate","PACE":"On-court pace","PLAYER_HEIGHT_INCHES":"Height","PLAYER_WEIGHT":"Weight","POSITION_G":"Guard-position indicator","POSITION_F":"Forward-position indicator","POSITION_C":"Center-position indicator","has_season_profile":"Previous-season player-profile presence indicator","season_stats_missing_fraction":"Fraction of planned source measurements missing from the previous-season profile"}
CONTEXTS = {"ptshot_0_dribbles":"Shots after zero dribbles","ptshot_3_6_dribbles":"Shots after three to six dribbles","ptshot_tight":"Tightly defended shots","ptshot_open":"Open shots","ptshot_wide_open":"Wide-open shots","ptshot_very_tight":"Very tightly defended shots","ptdef_overall":"Overall defended shots","ptdef_3_pointers":"Defended three-pointers","ptdef_2_pointers":"Defended two-pointers","ptdef_less_than_6ft":"Defended shots within six feet","ptdef_less_than_10ft":"Defended shots within ten feet","ptdef_greater_than_15ft":"Defended shots beyond fifteen feet"}


def definition(name,info):
    family,metric=info.get("family","derived"),info.get("metric",name)
    if name=="season_stats_missing_fraction":return "Fraction missing across all 592 planned source measurements in the previous-season profile; not the selected-feature missing fraction."
    if family=="scoring" and metric in {"PCT_AST_2PM","PCT_AST_3PM"}:return "Share of the player's made "+("two-point" if metric=="PCT_AST_2PM" else "three-point")+" shots assisted by teammates; an off-ball/creation-style cue."
    if family=="usage" and metric.startswith("PCT_"):return "Player share of the team's "+WORDS.get(metric[4:],metric[4:].replace("_"," ").lower())+" while the player is on court; a team-relative role share."
    if family=="track_defense" and metric.startswith("DEF_RIM_"):
        return {"DEF_RIM_FGA":"Opponent shot attempts at the rim defended by this player, per game; assignment/opportunity volume.","DEF_RIM_FGM":"Opponent shots made at the rim defended by this player, per game.","DEF_RIM_FG_PCT":"Opponent shooting accuracy at the rim while defended by this player; includes opponent/assignment context."}[metric]
    if family=="hustle" and metric=="BOX_OUT_PLAYER_TEAM_REBS":return "Team rebounds following the player's box-outs, per game; includes teammates' rebounds."
    if family=="hustle" and metric=="BOX_OUT_PLAYER_REBS":return "Player's own rebounds following their box-outs, per game."
    if info.get("unit")=="points_per_drive":return "Points scored per drive; a scoring rate, not a bounded percentage."
    if info.get("unit")=="points_per_touch":return "Points scored per "+family.removeprefix("track_").replace("touch"," touch")+"; a scoring rate, not a bounded percentage."
    if metric.startswith("NS_") or metric=="NORMAL_FG_PCT":
        return CONTEXTS.get(family,family)+": opponents' normal shooting accuracy baseline; not the defender's own shooting accuracy."
    text=WORDS.get(metric)
    if text is None:
        text=metric.replace("_PCT"," percentage").replace("_FREQ"," frequency").replace("_"," ").lower()
        for a,b in (("fg3a","three-point attempts"),("fg3m","three-pointers made"),("fg2a","two-point attempts"),("fg2m","two-pointers made"),("fga","field-goal attempts"),("fgm","field goals made"),("fta","free-throw attempts"),("ftm","free throws made"),("efg","effective field-goal"),("ast","assists"),("tov","turnovers"),("oreb","offensive rebound"),("dreb","defensive rebound"),("reb","rebound"),("pts","points"),("avg","average")):
            text=re.sub(r"\b"+a+r"\b",b,text)
        text=text[0].upper()+text[1:]
    if family in CONTEXTS:text=CONTEXTS[family]+": "+text.lower()
    return text+"; source unit: "+info.get("unit","binary flag" if name=="has_season_profile" else "fraction")+"."


def identity_groups(names):
    """Predeclared source identities; labels are never consulted."""
    available=set(names);groups=[]
    def add(*members):
        if set(members)<=available:groups.append(tuple(members))
    add("hustle_CONTESTED_SHOTS","hustle_CONTESTED_SHOTS_2PT","hustle_CONTESTED_SHOTS_3PT")
    add("ptdef_overall_D_FGA","ptdef_2_pointers_FG2A","ptdef_3_pointers_FG3A")
    add("ptdef_overall_D_FGA","ptdef_3_pointers_FREQ","ptdef_2_pointers_FG2A")
    add("ptdef_overall_D_FGA","ptdef_2_pointers_FREQ","ptdef_3_pointers_FG3A")
    add("track_possessions_TOUCHES","track_possessions_AVG_SEC_PER_TOUCH","track_possessions_TIME_OF_POSS")
    add("track_possessions_TOUCHES","track_possessions_PTS_PER_TOUCH","track_possessions_POINTS")
    add(*["ptshot_"+context+"_FGA_FREQUENCY" for context in ("very_tight","tight","open","wide_open")])
    for side in ("OREB","DREB"):
        prefix="track_rebounding_"+side
        add(prefix,prefix+"_CONTEST",prefix+"_UNCONTEST")
        add(prefix,prefix+"_CONTEST",prefix+"_CONTEST_PCT")
        add(prefix,prefix+"_CHANCES",prefix+"_CHANCE_PCT")
    for metric in ("PASSES","AST","PF","TOV","PTS"):
        add("track_drives_DRIVES","track_drives_DRIVE_"+metric,"track_drives_DRIVE_"+metric+"_PCT")
    for context in ("ELBOW","POST","PAINT"):
        prefix="track_"+context.lower()+"touch_"+context+"_TOUCH_"
        touches="track_possessions_"+context+"_TOUCHES"
        add(touches,"track_possessions_PTS_PER_"+context+"_TOUCH",prefix+"PTS")
        for metric in ("PASSES","AST","TOV","FOULS"):
            add(touches,prefix+metric,prefix+metric+"_PCT")
    for family in ("ptdef_3_pointers","ptdef_2_pointers","ptdef_less_than_6ft","ptdef_less_than_10ft","ptdef_greater_than_15ft"):
        denominator={"ptdef_3_pointers":"FG3A","ptdef_2_pointers":"FG2A","ptdef_less_than_6ft":"FGA_LT_06","ptdef_less_than_10ft":"FGA_LT_10","ptdef_greater_than_15ft":"FGA_GT_15"}[family]
        add("ptdef_overall_D_FGA",family+"_FREQ",family+"_"+denominator)
    for name in names:
        if name.endswith("_FGA"):
            prefix=name[:-3];add(name,prefix+"FG2A",prefix+"FG3A")
        if name.endswith("_FGA_FREQUENCY"):
            prefix=name[:-len("FGA_FREQUENCY")];add(name,prefix+"FG2A_FREQUENCY",prefix+"FG3A_FREQUENCY")
        for pct,made,attempt in (("FG3_PCT","FG3M","FG3A"),("FG2_PCT","FG2M","FG2A"),("FT_PCT","FTM","FTA"),("FG_PCT","FGM","FGA")):
            if name.endswith(pct):
                prefix=name[:-len(pct)];add(name,prefix+made,prefix+attempt)
    return list(dict.fromkeys(groups))


def pair_correlation(left,right,min_overlap=100):
    valid=np.isfinite(left)&np.isfinite(right)
    if valid.sum()<min_overlap:return 0.
    x,y=left[valid],right[valid]
    if not x.std()>0 or not y.std()>0:return 0.
    return float(np.corrcoef(x,y)[0,1])


def select(output_dir=OUTPUT,parent_data=PARENT,*,max_correlation=.98):
    output,parent=Path(output_dir).resolve(),Path(parent_data).resolve()
    if (output/"feature_sets.json").exists():raise ValueError("Preserve frozen selections; choose a fresh output directory")
    reference=parent/"chronological_game/seed_42"
    state=read_json(reference/"preprocessing.json")
    plan_path=ROOT/"project/data/feature_plan.json"
    old_flags_path=HERE.parent/"stints_regular_season_features/feature_set.json"
    plan=read_json(plan_path);names=plan["feature_names"]
    summary=read_json(parent/"summary.json")
    raw=Path(summary["raw_dir"])
    metadata_path=raw/"profiles/feature_manifest.json"
    metadata={name:correct_feature_descriptor(info) for name,info in read_json(metadata_path)["features"].items()}
    flag_names=set(read_json(old_flags_path)["excluded_feature_names"])
    keys=pd.read_parquet(parent/"chronological_game/profile_keys.parquet").sort_values("profile_index").reset_index(drop=True)
    training_indices=np.array(state["training_profile_indices"],np.int64)
    training_keys=keys.iloc[training_indices].copy()
    values=np.load(parent/"chronological_game/raw_profiles.npy",allow_pickle=False)[training_indices].astype(float)
    present=training_keys.has_season_profile.to_numpy(bool)
    source=pd.read_parquet(raw/"profiles/profiles.parquet")
    source=training_keys[KEYS].merge(source,on=KEYS,how="left",validate="one_to_one",sort=False)
    records=[]
    for j,name in enumerate(names):
        info=metadata.get(name,{})
        column=values[:,j]
        observed=column[present&np.isfinite(column)]
        if name in {"has_season_profile","season_stats_missing_fraction"}:observed=column[np.isfinite(column)]
        lower,q1,median,q3,upper=np.percentile(observed,[3,25,50,75,97]) if len(observed) else [0.]*5
        clipped=np.clip(observed,lower,upper)
        binary=name.startswith("POSITION_") or name=="has_season_profile"
        reasons=[]
        coverage=float(np.isfinite(column[present]).mean())
        if name in flag_names:reasons.append("Predeclared prior reliability flag; not reconsidered using model outcomes.")
        if coverage<.9:reasons.append("Fewer than 90% of training-present player profiles have an observed value.")
        if len(np.unique(clipped))<(2 if binary else 5):reasons.append("Insufficient distinct values after training 3rd/97th percentile clipping.")
        if not binary and q3<=q1:reasons.append("Zero interquartile range across observed training values.")
        semantic=semantic_exclusion(name,info)
        if semantic:reasons.append(semantic)
        opportunities,opportunity_formula=opportunity(name,info,source,metadata)
        opportunity_median=adequate_fraction=None
        if opportunities is not None:
            mask=present&np.isfinite(column)&np.isfinite(opportunities)&(opportunities>=0)
            if mask.any():
                opportunity_median=float(np.median(opportunities[mask]))
                adequate_fraction=float(np.mean(opportunities[mask]>=30))
                if info.get("kind")=="percentage" and opportunity_median<30:
                    reasons.append("Median inferable annual event exposure is below 30; percentage too sparse.")
        # Annual repeatability is descriptive: roles legitimately change.
        annual=pd.DataFrame(dict(player_id=training_keys.player_id.to_numpy(),year=training_keys.season.str[:4].astype(int).to_numpy(),value=column))
        annual=annual.loc[present].merge(annual.loc[present].assign(year=lambda x:x.year+1),on=["player_id","year"],suffixes=("_later","_earlier"))
        annual=annual.loc[np.isfinite(annual.value_later)&np.isfinite(annual.value_earlier)]
        stability=float(annual.value_later.rank().corr(annual.value_earlier.rank())) if len(annual)>=30 and annual.value_later.nunique()>1 and annual.value_earlier.nunique()>1 else None
        if stability is not None and not np.isfinite(stability):stability=None
        d=domain(name,info)
        priority=PRIORITY.index(name) if name in PRIORITY else len(PRIORITY)+names.index(name)
        score=coverage+(.15*max(stability,0) if stability is not None else 0)+(.05*adequate_fraction if adequate_fraction is not None else 0)
        records.append(dict(feature=name,original_index=j,domain=d,family=info.get("family","derived"),metric=info.get("metric",name),
            definition=definition(name,info),unit=info.get("unit","indicator" if binary else "fraction"),
            kind=info.get("kind","derived"),complementarity_cue=DOMAIN_DESCRIPTIONS[d][1],
            context_caution="On-court/team/opponent context; not isolated individual skill." if d=="performance_context" else "Season aggregate and opportunity dependent; not a causal pair-synergy measurement.",
            training_profile_coverage=coverage,observed_training_profiles=len(observed),
            observed_variance=float(np.var(observed)) if len(observed) else 0.,observed_iqr=float(q3-q1),
            clipped_variance=float(np.var(clipped)) if len(clipped) else 0.,distinct_clipped_values=len(np.unique(clipped)),
            clip_lower=float(lower),clip_upper=float(upper),opportunity_formula=opportunity_formula,
            approximate_median_annual_opportunities=opportunity_median,exposure_at_least_30_fraction=adequate_fraction,
            annual_spearman=stability,annual_profile_pairs=len(annual),quality_score=score,priority=priority,
            predeclared_flag=name in flag_names,eligible=not reasons,reasons=reasons,
            selected_120=False,selected_180=False,redundant_with=None,redundancy_correlation=None,redundancy_basis=None,identity_conflict=None))
    by_name={record["feature"]:record for record in records}
    selected=[]
    identities=identity_groups(names)
    normalized=np.load(reference/"profiles.npy",allow_pickle=False)[training_indices].astype(float)
    def consider(record):
        if not record["eligible"] or record["feature"] in selected:return False
        trial=set(selected)|{record["feature"]}
        for members in identities:
            if record["feature"] in members and set(members)<=trial:
                record["identity_conflict"]=" | ".join(members)
                return False
        for prior in selected:
            corr=pair_correlation(values[:,record["original_index"]],values[:,by_name[prior]["original_index"]])
            if abs(corr)>=max_correlation:
                record["redundant_with"],record["redundancy_correlation"],record["redundancy_basis"]=prior,corr,"jointly_observed_raw"
                return False
            normalized_corr=pair_correlation(normalized[:,record["original_index"]],normalized[:,by_name[prior]["original_index"]])
            if abs(normalized_corr)>=max_correlation:
                record["redundant_with"],record["redundancy_correlation"],record["redundancy_basis"]=prior,normalized_corr,"training_normalized"
                return False
        selected.append(record["feature"])
        return True
    for name in RESERVED:
        if name in by_name:consider(by_name[name])
    # Alternate domains so no source's numerous shot splits crowd out defense,
    # body size, playmaking, screening and rebounding.
    queues={d:sorted([record for record in records if record["domain"]==d and record["eligible"] and record["feature"] not in RESERVED],
                     key=lambda record:(record["priority"] if record["feature"] in PRIORITY else len(PRIORITY),-record["quality_score"],record["original_index"])) for d in DOMAIN_DESCRIPTIONS}
    domain_order=["creation_passing","spacing_shot_style","defense","rebounding","rim_pressure_finishing","touch_finishing","scoring_efficiency","screening_hustle","physical_movement","performance_context"]
    while len(selected)<180 and any(queues.values()):
        added=False
        for d in domain_order:
            while queues[d]:
                record=queues[d].pop(0)
                if consider(record):added=True;break
            if len(selected)>=180:break
        # Exposure channels already enter via RESERVED; any unused ones have
        # no reason to pad a basketball feature quota.
        queues["exposure_missingness"]=[]
        if not added:break
    if len(selected)<180:raise ValueError(f"Only {len(selected)} reliable nonredundant candidates; do not pad to 180")
    sets={"120":selected[:120],"180":selected,"507":names}
    for record in records:
        record["selected_120"]=record["feature"] in sets["120"]
        record["selected_180"]=record["feature"] in sets["180"]
        if record["selected_180"]:record["decision"]="Retained for domain coverage, reliability and nonredundant train-input variation."
        elif record["reasons"]:record["decision"]=" ".join(record["reasons"])
        elif record["identity_conflict"]:record["decision"]="Would complete a predeclared total/product/complement identity: "+record["identity_conflict"]+"."
        elif record["redundant_with"]:record["decision"]="Training correlation exceeds threshold ("+record["redundancy_basis"]+"); prefer "+record["redundant_with"]+"."
        else:record["decision"]="Eligible extension candidate below the domain-balanced 180-feature cutoff."
    sources=[Path(__file__),ROOT/"project/download/catalog.py",plan_path,metadata_path,raw/"profiles/profiles.parquet",old_flags_path,
             parent/"chronological_game/raw_profiles.npy",parent/"chronological_game/profile_keys.parquet",reference/"preprocessing.json",reference/"train.npz"]
    manifest=dict(version=1,name="curated_train_only_physical_performance_style_v1",feature_sets=sets,original_feature_names=names,
        source_sha256={str(path.resolve()):digest(path) for path in sources},reference_policy="chronological_game",reference_seed=42,
        reference_training_profile_indices=training_indices.tolist(),training_profile_count=len(training_indices),training_available_profile_count=int(present.sum()),
        feature_selection_uses_outcomes=False,dev_opened=False,test_opened=False,maximum_pairwise_absolute_correlation=max_correlation,
        coverage_threshold_among_available_profiles=.9,minimum_median_inferable_percentage_opportunities=30,
        nested=True,predeclared_identity_groups=[list(group) for group in identities],no_complete_selected_identity_group=True,
        domain_counts={size:dict(Counter(by_name[name]["domain"] for name in subset)) for size,subset in sets.items() if size!="507"},
        interpretation="Player-level physical, performance and style cues that permit interaction models; no feature directly establishes causal pair synergy.")
    output.mkdir(parents=True,exist_ok=True)
    (output/"feature_sets.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    fields=list(records[0])
    for filename,rows in (("candidate_audit.csv",records),("feature_cards.csv",[by_name[name] for name in selected])):
        with (output/filename).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            writer.writerows([row|dict(reasons=" | ".join(row["reasons"])) for row in rows])
    (output/"candidate_audit.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    lines=["# Curated physical, performance and style features","",
        "These nested 120- and 180-feature sets use only chronological TRAIN player-profile inputs. No stint outcomes, dev/test profiles, fitted-model importance or test performance selects columns. Both whole-game policies reuse this one frozen list.","",
        "Every selected feature has ≥90% observed coverage among available training profiles, meaningful observed/clipped variation, no predeclared reliability flag, and no selected pair with |correlation|≥0.98 on jointly observed raw or normalized training values. Continuous features require nonzero observed IQR and at least five clipped values; binary position/presence indicators require both 0 and 1, rather than nonzero IQR. Presence-indicator variance uses all training keys, while continuous reliability/coverage uses available prior profiles. No complete prespecified sum/product/complement identity is retained. Inferable percentage opportunities must have median approximate annual count ≥30; annual-count sources are not multiplied by games twice. Missing previous-season players remain imputation cases; they are not removed.","",
        "A 180-feature count is a candidate capacity, not a guarantee of 180 independent mechanisms. Statistical independence is neither expected nor required. Explicit aliases, unit conversions, deterministic complements, totals and repeated age/exposure fields are removed; meaningful related measurements can remain.","",
        "Player styles can provide cues for creator×shooter, screener×handler, rim-pressure×spacing, rim/perimeter defense, and box-out×rebounder interactions. They are not measured pair synergy. Physical data include height, weight, age, position and average-movement proxies; wingspan, jumping, maximal speed, agility and strength were not collected.","",
        "## Domain coverage","","| Domain | 120 features | 180 features |","| --- | ---: | ---: |"]
    for d,(description,_) in DOMAIN_DESCRIPTIONS.items():lines.append(f"| {description} | {manifest['domain_counts']['120'].get(d,0)} | {manifest['domain_counts']['180'].get(d,0)} |")
    lines += ["","## Selected feature cards","","The full CSV includes source units, observed variance/IQR, 3rd/97th-percentile variation, coverage, approximate opportunities, annual repeatability and every exclusion/redundancy decision. Annual repeatability is descriptive because roles legitimately change.","","| # | Feature | Domain | In 120 | Meaning | Train coverage | IQR | Median annual opportunities |","| ---: | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for i,name in enumerate(selected,1):
        r=by_name[name];opp="not inferable" if r["approximate_median_annual_opportunities"] is None else f"{r['approximate_median_annual_opportunities']:.1f}"
        lines.append(f"| {i} | `{name}` | {r['domain']} | {'yes' if r['selected_120'] else 'extension'} | {r['definition']} | {r['training_profile_coverage']:.1%} | {r['observed_iqr']:.4g} | {opp} |")
    lines += ["","[Frozen manifest](feature_sets.json) · [Feature cards](feature_cards.csv) · [All 507 decisions](candidate_audit.csv)",""]
    (output/"FEATURES.md").write_text("\n".join(lines))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--parent-data",type=Path,default=PARENT)
    args=parser.parse_args()
    result=select(args.output_dir,args.parent_data)
    print({key:result[key] for key in ("name","domain_counts","training_profile_count","training_available_profile_count")})


if __name__=="__main__":main()
