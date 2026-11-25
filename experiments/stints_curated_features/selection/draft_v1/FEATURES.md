# Curated physical, performance and style features

These nested 120- and 180-feature sets use only chronological TRAIN player-profile inputs. No stint outcomes, dev/test profiles, fitted-model importance or test performance selects columns. Both whole-game policies reuse this one frozen list.

Every selected feature has ≥90% observed coverage among available training profiles, meaningful observed/clipped variation, no predeclared reliability flag, and no selected pair with |correlation|≥0.98 on jointly observed training values. Inferable percentage opportunities must have median approximate annual count ≥30. Missing previous-season players remain imputation cases; they are not removed.

A 180-feature count is a candidate capacity, not a guarantee of 180 independent mechanisms. Statistical independence is neither expected nor required. Explicit aliases, unit conversions, deterministic complements, totals and repeated age/exposure fields are removed; meaningful related measurements can remain.

Player styles can provide cues for creator×shooter, screener×handler, rim-pressure×spacing, rim/perimeter defense, and box-out×rebounder interactions. They are not measured pair synergy. Physical data include height, weight, age, position and average-movement proxies; wingspan, jumping, maximal speed, agility and strength were not collected.

## Domain coverage

| Domain | 120 features | 180 features |
| --- | ---: | ---: |
| Body size, age, position and observed movement proxies | 8 | 8 |
| Prior-season exposure and feature availability | 3 | 3 |
| Individual scoring volume and scoring efficiency | 10 | 10 |
| Ball handling, touches, passing and creation | 14 | 17 |
| Shot location, off-ball shooting and shot-creation style | 14 | 29 |
| Driving, rim pressure and contact finishing | 13 | 13 |
| Paint, post and elbow touches and their outcomes | 14 | 23 |
| Offensive/defensive rebounding and box-out roles | 14 | 26 |
| Defensive activity, rim defense and defended-shot context | 14 | 28 |
| Screening and non-box-score activity | 3 | 3 |
| On-court performance and team-relative role summaries | 13 | 20 |

## Selected feature cards

The full CSV includes source units, observed variance/IQR, 3rd/97th-percentile variation, coverage, approximate opportunities, annual repeatability and every exclusion/redundancy decision. Annual repeatability is descriptive because roles legitimately change.

| # | Feature | Domain | In 120 | Meaning | Train coverage | IQR | Median annual opportunities |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | `bio_PLAYER_HEIGHT_INCHES` | physical_movement | yes | Height; source unit: inches. | 100.0% | 5 | not inferable |
| 2 | `bio_PLAYER_WEIGHT` | physical_movement | yes | Weight; source unit: pounds. | 99.8% | 30 | not inferable |
| 3 | `base_pg_AGE` | physical_movement | yes | Age; source unit: years. | 100.0% | 6 | not inferable |
| 4 | `POSITION_G` | physical_movement | yes | Guard-position indicator; source unit: binary. | 100.0% | 1 | not inferable |
| 5 | `POSITION_F` | physical_movement | yes | Forward-position indicator; source unit: binary. | 100.0% | 1 | not inferable |
| 6 | `POSITION_C` | physical_movement | yes | Center-position indicator; source unit: binary. | 100.0% | 0 | not inferable |
| 7 | `track_speeddistance_AVG_SPEED_OFF` | physical_movement | yes | Average speed off; source unit: mph. | 97.7% | 0.4 | not inferable |
| 8 | `track_speeddistance_AVG_SPEED_DEF` | physical_movement | yes | Average speed def; source unit: mph. | 97.7% | 0.305 | not inferable |
| 9 | `base_pg_GP` | exposure_missingness | yes | Games played; source unit: games. | 100.0% | 32.25 | not inferable |
| 10 | `base_pg_MIN` | exposure_missingness | yes | Minutes per game; source unit: minutes_per_game. | 100.0% | 15.22 | not inferable |
| 11 | `has_season_profile` | exposure_missingness | yes | Previous-season player-profile presence indicator; source unit: binary flag. | 100.0% | 0 | not inferable |
| 12 | `track_passing_POTENTIAL_AST` | creation_passing | yes | Potential assists; source unit: per_game. | 100.0% | 3.9 | not inferable |
| 13 | `track_catchshoot_CATCH_SHOOT_FG3A` | spacing_shot_style | yes | Catch shoot three-point attempts; source unit: per_game. | 96.4% | 2.275 | not inferable |
| 14 | `track_defense_DEF_RIM_FGA` | defense | yes | Def rim field-goal attempts; source unit: per_game. | 100.0% | 1.6 | not inferable |
| 15 | `hustle_OFF_BOXOUTS` | rebounding | yes | Off boxouts; source unit: per_game. | 99.9% | 0.15 | not inferable |
| 16 | `track_drives_DRIVES` | rim_pressure_finishing | yes | Drives; source unit: per_game. | 100.0% | 5.6 | not inferable |
| 17 | `track_possessions_ELBOW_TOUCHES` | touch_finishing | yes | Elbow touches; source unit: per_game. | 100.0% | 0.8 | not inferable |
| 18 | `base_p100_PTS` | scoring_efficiency | yes | Points; source unit: per_100_possessions. | 97.7% | 8.55 | not inferable |
| 19 | `hustle_SCREEN_ASSISTS` | screening_hustle | yes | Screen assists; source unit: per_game. | 99.9% | 0.67 | not inferable |
| 20 | `advanced_USG_PCT` | performance_context | yes | Usage percentage; source unit: fraction. | 97.7% | 0.0715 | not inferable |
| 21 | `track_passing_SECONDARY_AST` | creation_passing | yes | Secondary assists; source unit: per_game. | 100.0% | 0.3 | not inferable |
| 22 | `track_catchshoot_CATCH_SHOOT_FG3_PCT` | spacing_shot_style | yes | Catch shoot fg3 percentage; source unit: fraction. | 94.1% | 0.083 | 120.2 |
| 23 | `track_defense_DEF_RIM_FG_PCT` | defense | yes | Def rim fg percentage; source unit: fraction. | 97.7% | 0.116 | 115.5 |
| 24 | `hustle_DEF_BOXOUTS` | rebounding | yes | Def boxouts; source unit: per_game. | 99.9% | 0.44 | not inferable |
| 25 | `track_drives_DRIVE_PASSES_PCT` | rim_pressure_finishing | yes | Drive passes percentage; source unit: fraction. | 97.7% | 0.191 | 173.8 |
| 26 | `track_possessions_POST_TOUCHES` | touch_finishing | yes | Post touches; source unit: per_game. | 100.0% | 0.5 | not inferable |
| 27 | `base_p100_FGA` | scoring_efficiency | yes | Field-goal attempts; source unit: per_100_possessions. | 97.7% | 6.6 | not inferable |
| 28 | `hustle_OFF_LOOSE_BALLS_RECOVERED` | screening_hustle | yes | Off loose balls recovered; source unit: per_game. | 99.9% | 0.17 | not inferable |
| 29 | `advanced_OFF_RATING` | performance_context | yes | On-court offensive rating; source unit: points_per_100_possessions. | 97.7% | 7.1 | not inferable |
| 30 | `track_passing_AST_TO_PASS_PCT` | creation_passing | yes | Assists to pass percentage; source unit: fraction. | 97.7% | 0.041 | not inferable |
| 31 | `scoring_PCT_AST_2PM` | spacing_shot_style | yes | Pct assists 2pm; source unit: fraction. | 97.7% | 0.2665 | not inferable |
| 32 | `hustle_DEFLECTIONS` | defense | yes | Deflections; source unit: per_game. | 99.9% | 0.96 | not inferable |
| 33 | `track_rebounding_OREB_CHANCES` | rebounding | yes | Offensive rebound chances; source unit: per_game. | 99.6% | 1.8 | not inferable |
| 34 | `track_drives_DRIVE_AST_PCT` | rim_pressure_finishing | yes | Drive assists percentage; source unit: fraction. | 97.7% | 0.0575 | 173.8 |
| 35 | `track_possessions_PAINT_TOUCHES` | touch_finishing | yes | Paint touches; source unit: per_game. | 100.0% | 2.3 | not inferable |
| 36 | `base_p100_FG3A` | scoring_efficiency | yes | Three-point attempts; source unit: per_100_possessions. | 97.7% | 4.85 | not inferable |
| 37 | `hustle_DEF_LOOSE_BALLS_RECOVERED` | screening_hustle | yes | Def loose balls recovered; source unit: per_game. | 99.9% | 0.17 | not inferable |
| 38 | `advanced_DEF_RATING` | performance_context | yes | On-court defensive rating; source unit: points_per_100_possessions. | 97.7% | 5.7 | not inferable |
| 39 | `track_possessions_AVG_SEC_PER_TOUCH` | creation_passing | yes | Average sec per touch; source unit: seconds_per_touch. | 97.7% | 2.6 | not inferable |
| 40 | `scoring_PCT_AST_3PM` | spacing_shot_style | yes | Pct assists 3pm; source unit: fraction. | 97.7% | 0.214 | not inferable |
| 41 | `hustle_CONTESTED_SHOTS_2PT` | defense | yes | Contested shots 2pt; source unit: per_game. | 99.9% | 1.725 | not inferable |
| 42 | `track_rebounding_DREB_CHANCES` | rebounding | yes | Defensive rebound chances; source unit: per_game. | 99.6% | 2.8 | not inferable |
| 43 | `base_p100_PFD` | rim_pressure_finishing | yes | Fouls drawn; source unit: per_100_possessions. | 97.7% | 2.2 | not inferable |
| 44 | `track_possessions_PTS_PER_ELBOW_TOUCH` | touch_finishing | yes | Points per elbow touch; source unit: points_per_touch. | 97.7% | 0.3625 | not inferable |
| 45 | `base_p100_FTA` | scoring_efficiency | yes | Free-throw attempts; source unit: per_100_possessions. | 97.7% | 2.9 | not inferable |
| 46 | `advanced_PIE` | performance_context | yes | Player Impact Estimate; source unit: impact_ratio. | 97.7% | 0.042 | not inferable |
| 47 | `track_possessions_AVG_DRIB_PER_TOUCH` | creation_passing | yes | Average drib per touch; source unit: dribbles_per_touch. | 97.7% | 2.21 | not inferable |
| 48 | `scoring_PCT_PTS_PAINT` | spacing_shot_style | yes | Pct points paint; source unit: fraction. | 97.7% | 0.258 | not inferable |
| 49 | `hustle_CONTESTED_SHOTS_3PT` | defense | yes | Contested shots 3pt; source unit: per_game. | 99.9% | 0.96 | not inferable |
| 50 | `track_rebounding_OREB_CONTEST_PCT` | rebounding | yes | Offensive rebound contest percentage; source unit: fraction. | 96.7% | 0.281 | not inferable |
| 51 | `track_drives_DRIVE_FG_PCT` | rim_pressure_finishing | yes | Drive fg percentage; source unit: fraction. | 97.7% | 0.1035 | 73.7 |
| 52 | `track_possessions_PTS_PER_POST_TOUCH` | touch_finishing | yes | Points per post touch; source unit: points_per_touch. | 97.7% | 0.571 | not inferable |
| 53 | `base_pg_FG_PCT` | scoring_efficiency | yes | Field-goal accuracy; source unit: fraction. | 97.7% | 0.082 | 401.5 |
| 54 | `advanced_PACE` | performance_context | yes | On-court pace; source unit: possessions_per_48_minutes. | 97.7% | 3.37 | not inferable |
| 55 | `base_p100_AST` | creation_passing | yes | Assists; source unit: per_100_possessions. | 97.7% | 3.4 | not inferable |
| 56 | `scoring_PCT_PTS_2PT_MR` | spacing_shot_style | yes | Pct points 2pt mr; source unit: fraction. | 97.7% | 0.067 | not inferable |
| 57 | `base_p100_STL` | defense | yes | Steals; source unit: per_100_possessions. | 97.7% | 0.7 | not inferable |
| 58 | `track_rebounding_DREB_CONTEST_PCT` | rebounding | yes | Defensive rebound contest percentage; source unit: fraction. | 96.7% | 0.118 | not inferable |
| 59 | `track_drives_DRIVE_PF_PCT` | rim_pressure_finishing | yes | Drive pf percentage; source unit: fraction. | 97.7% | 0.057 | 173.8 |
| 60 | `track_possessions_PTS_PER_PAINT_TOUCH` | touch_finishing | yes | Points per paint touch; source unit: points_per_touch. | 97.7% | 0.3975 | not inferable |
| 61 | `base_pg_FG3_PCT` | scoring_efficiency | yes | Three-point accuracy; source unit: fraction. | 97.7% | 0.0875 | 153.9 |
| 62 | `misc_PTS_PAINT` | performance_context | yes | Points paint; source unit: per_game. | 100.0% | 4.4 | not inferable |
| 63 | `base_p100_TOV` | creation_passing | yes | Turnovers; source unit: per_100_possessions. | 97.7% | 1.2 | not inferable |
| 64 | `scoring_PCT_PTS_FB` | spacing_shot_style | yes | Pct points fb; source unit: fraction. | 97.7% | 0.08 | not inferable |
| 65 | `base_p100_BLK` | defense | yes | Blocks; source unit: per_100_possessions. | 97.7% | 0.8 | not inferable |
| 66 | `track_rebounding_OREB_CHANCE_DEFER` | rebounding | yes | Offensive rebound chance defer; source unit: per_game. | 99.6% | 0.1 | not inferable |
| 67 | `track_drives_DRIVE_FGA` | rim_pressure_finishing | yes | Drive field-goal attempts; source unit: per_game. | 100.0% | 2.4 | not inferable |
| 68 | `track_painttouch_PAINT_TOUCH_FGA` | touch_finishing | yes | Paint touch field-goal attempts; source unit: per_game. | 100.0% | 1.1 | not inferable |
| 69 | `base_pg_FT_PCT` | scoring_efficiency | yes | Free-throw accuracy; source unit: fraction. | 97.7% | 0.137 | 78.2 |
| 70 | `misc_PTS_FB` | performance_context | yes | Points fb; source unit: per_game. | 100.0% | 1.3 | not inferable |
| 71 | `advanced_TM_TOV_PCT` | creation_passing | yes | Tm turnovers percentage; source unit: percent. | 97.7% | 3.5 | not inferable |
| 72 | `scoring_PCT_PTS_FT` | spacing_shot_style | yes | Pct points ft; source unit: fraction. | 97.7% | 0.0815 | not inferable |
| 73 | `base_p100_PF` | defense | yes | Personal fouls; source unit: per_100_possessions. | 97.7% | 1.7 | not inferable |
| 74 | `track_rebounding_DREB_CHANCE_DEFER` | rebounding | yes | Defensive rebound chance defer; source unit: per_game. | 99.6% | 0.4 | not inferable |
| 75 | `track_drives_DRIVE_PASSES` | rim_pressure_finishing | yes | Drive passes; source unit: per_game. | 100.0% | 2.4 | not inferable |
| 76 | `track_posttouch_POST_TOUCH_FGA` | touch_finishing | yes | Post touch field-goal attempts; source unit: per_game. | 100.0% | 0.2 | not inferable |
| 77 | `advanced_TS_PCT` | scoring_efficiency | yes | True-shooting percentage; source unit: fraction. | 97.7% | 0.0715 | not inferable |
| 78 | `misc_PTS_OFF_TOV` | performance_context | yes | Points off turnovers; source unit: per_game. | 100.0% | 1.2 | not inferable |
| 79 | `track_passing_PASSES_MADE` | creation_passing | yes | Passes made; source unit: per_game. | 100.0% | 19.8 | not inferable |
| 80 | `shotloc_SHOT_CORNER_3_FGA` | spacing_shot_style | yes | Shot corner 3 field-goal attempts; source unit: per_game. | 100.0% | 0.8 | not inferable |
| 81 | `base_p100_BLKA` | defense | yes | Shots blocked against the player; source unit: per_100_possessions. | 97.7% | 0.6 | not inferable |
| 82 | `track_rebounding_AVG_OREB_DIST` | rebounding | yes | Average offensive rebound dist; source unit: source_api_scale. | 96.7% | 5.6 | not inferable |
| 83 | `track_drives_DRIVE_AST` | rim_pressure_finishing | yes | Drive assists; source unit: per_game. | 100.0% | 0.525 | not inferable |
| 84 | `track_elbowtouch_ELBOW_TOUCH_FGA` | touch_finishing | yes | Elbow touch field-goal attempts; source unit: per_game. | 100.0% | 0.3 | not inferable |
| 85 | `advanced_EFG_PCT` | scoring_efficiency | yes | Effective field-goal percentage; source unit: fraction. | 97.7% | 0.073 | 23051.0 |
| 86 | `misc_PTS_2ND_CHANCE` | performance_context | yes | Points 2nd chance; source unit: per_game. | 100.0% | 1.1 | not inferable |
| 87 | `track_passing_PASSES_RECEIVED` | creation_passing | yes | Passes received; source unit: per_game. | 100.0% | 21.62 | not inferable |
| 88 | `shotloc_SHOT_CORNER_3_FG_PCT` | spacing_shot_style | yes | Shot corner 3 fg percentage; source unit: fraction. | 97.7% | 0.149 | 40.0 |
| 89 | `ptdef_3_pointers_FREQ` | defense | yes | Defended three-pointers: freq; source unit: fraction. | 96.4% | 0.111 | not inferable |
| 90 | `track_rebounding_AVG_DREB_DIST` | rebounding | yes | Average defensive rebound dist; source unit: source_api_scale. | 96.7% | 2.5 | not inferable |
| 91 | `track_drives_DRIVE_FTA` | rim_pressure_finishing | yes | Drive free-throw attempts; source unit: per_game. | 100.0% | 0.8 | not inferable |
| 92 | `track_painttouch_PAINT_TOUCH_PASSES` | touch_finishing | yes | Paint touch passes; source unit: per_game. | 100.0% | 0.5 | not inferable |
| 93 | `base_p100_PLUS_MINUS` | scoring_efficiency | yes | Plus minus; source unit: source_api_scale. | 97.7% | 9.5 | not inferable |
| 94 | `usage_PCT_FG3A` | performance_context | yes | Pct three-point attempts; source unit: fraction. | 97.8% | 0.129 | not inferable |
| 95 | `track_passing_FT_AST` | creation_passing | yes | Ft assists; source unit: per_game. | 100.0% | 0.2 | not inferable |
| 96 | `shotloc_SHOT_ABOVE_THE_BREAK_3_FGA` | spacing_shot_style | yes | Shot above the break 3 field-goal attempts; source unit: per_game. | 100.0% | 2.7 | not inferable |
| 97 | `ptdef_less_than_6ft_FREQ` | defense | yes | Defended shots within six feet: freq; source unit: fraction. | 96.4% | 0.09 | not inferable |
| 98 | `base_p100_OREB` | rebounding | yes | Offensive rebounds; source unit: per_100_possessions. | 97.7% | 2.1 | not inferable |
| 99 | `track_drives_DRIVE_TOV` | rim_pressure_finishing | yes | Drive turnovers; source unit: per_game. | 100.0% | 0.3 | not inferable |
| 100 | `track_posttouch_POST_TOUCH_PTS` | touch_finishing | yes | Post touch points; source unit: per_game. | 100.0% | 0.225 | not inferable |
| 101 | `usage_PCT_AST` | performance_context | yes | Pct assists; source unit: fraction. | 97.8% | 0.131 | not inferable |
| 102 | `track_possessions_TIME_OF_POSS` | creation_passing | yes | Time of poss; source unit: per_game. | 100.0% | 2.2 | not inferable |
| 103 | `shotloc_SHOT_ABOVE_THE_BREAK_3_FG_PCT` | spacing_shot_style | yes | Shot above the break 3 fg percentage; source unit: fraction. | 97.7% | 0.099 | 100.1 |
| 104 | `ptdef_less_than_6ft_LT_06_PCT` | defense | yes | Defended shots within six feet: lt 06 percentage; source unit: fraction. | 96.4% | 0.082 | 172.5 |
| 105 | `base_p100_DREB` | rebounding | yes | Defensive rebounds; source unit: per_100_possessions. | 97.7% | 3.4 | not inferable |
| 106 | `track_drives_DRIVE_PF` | rim_pressure_finishing | yes | Drive pf; source unit: per_game. | 100.0% | 0.4 | not inferable |
| 107 | `track_elbowtouch_ELBOW_TOUCH_PTS` | touch_finishing | yes | Elbow touch points; source unit: per_game. | 100.0% | 0.6 | not inferable |
| 108 | `usage_PCT_FG3M` | performance_context | yes | Pct three-pointers made; source unit: fraction. | 97.8% | 0.1523 | not inferable |
| 109 | `track_possessions_FRONT_CT_TOUCHES` | creation_passing | yes | Front ct touches; source unit: per_game. | 100.0% | 14.5 | not inferable |
| 110 | `shotloc_SHOT_RESTRICTED_AREA_FGA` | spacing_shot_style | yes | Shot restricted area field-goal attempts; source unit: per_game. | 100.0% | 2.1 | not inferable |
| 111 | `ptdef_less_than_6ft_NS_LT_06_PCT` | defense | yes | Defended shots within six feet: ns lt 06 percentage; source unit: fraction. | 96.4% | 0.014 | not inferable |
| 112 | `hustle_BOX_OUT_PLAYER_TEAM_REBS` | rebounding | yes | Box out player team rebs; source unit: per_game. | 99.9% | 0.51 | not inferable |
| 113 | `track_drives_DRIVE_PTS_PCT` | rim_pressure_finishing | yes | Drive points percentage; source unit: fraction. | 97.7% | 0.258 | 173.8 |
| 114 | `track_elbowtouch_ELBOW_TOUCH_PASSES` | touch_finishing | yes | Elbow touch passes; source unit: per_game. | 100.0% | 0.4 | not inferable |
| 115 | `usage_PCT_BLK` | performance_context | yes | Pct blk; source unit: fraction. | 97.8% | 0.1823 | not inferable |
| 116 | `track_possessions_PTS_PER_TOUCH` | creation_passing | yes | Points per touch; source unit: points_per_touch. | 97.7% | 0.115 | not inferable |
| 117 | `shotloc_SHOT_RESTRICTED_AREA_FG_PCT` | spacing_shot_style | yes | Shot restricted area fg percentage; source unit: fraction. | 97.7% | 0.111 | 109.2 |
| 118 | `ptdef_greater_than_15ft_FREQ` | defense | yes | Defended shots beyond fifteen feet: freq; source unit: fraction. | 96.4% | 0.09875 | not inferable |
| 119 | `hustle_BOX_OUT_PLAYER_REBS` | rebounding | yes | Box out player rebs; source unit: per_game. | 99.9% | 0.29 | not inferable |
| 120 | `track_painttouch_PAINT_TOUCH_FTA` | touch_finishing | yes | Paint touch free-throw attempts; source unit: per_game. | 100.0% | 0.3 | not inferable |
| 121 | `usage_PCT_FTA` | performance_context | extension | Pct free-throw attempts; source unit: fraction. | 97.8% | 0.1322 | not inferable |
| 122 | `track_possessions_POINTS` | creation_passing | extension | Points; source unit: per_game. | 100.0% | 9 | not inferable |
| 123 | `shotloc_SHOT_IN_THE_PAINT_NON_RA_FGA` | spacing_shot_style | extension | Shot in the paint non ra field-goal attempts; source unit: per_game. | 100.0% | 1.6 | not inferable |
| 124 | `hustle_CHARGES_DRAWN` | defense | extension | Charges drawn; source unit: per_game. | 99.9% | 0.05 | not inferable |
| 125 | `track_defense_DREB` | rebounding | extension | Defensive rebounds; source unit: per_game. | 100.0% | 2.1 | not inferable |
| 126 | `track_painttouch_PAINT_TOUCH_FOULS` | touch_finishing | extension | Paint touch fouls; source unit: per_game. | 100.0% | 0.2 | not inferable |
| 127 | `usage_PCT_FGM` | performance_context | extension | Pct field goals made; source unit: fraction. | 97.8% | 0.076 | not inferable |
| 128 | `track_possessions_TOUCHES` | creation_passing | extension | Touches; source unit: per_game. | 100.0% | 27.9 | not inferable |
| 129 | `shotloc_SHOT_IN_THE_PAINT_NON_RA_FG_PCT` | spacing_shot_style | extension | Shot in the paint non ra fg percentage; source unit: fraction. | 97.7% | 0.1305 | 63.8 |
| 130 | `hustle_CONTESTED_SHOTS` | defense | extension | Contested shots; source unit: per_game. | 99.9% | 2.55 | not inferable |
| 131 | `track_rebounding_OREB_CONTEST` | rebounding | extension | Offensive rebound contest; source unit: per_game. | 99.6% | 0.6 | not inferable |
| 132 | `track_painttouch_PAINT_TOUCH_FTM` | touch_finishing | extension | Paint touch free throws made; source unit: per_game. | 100.0% | 0.3 | not inferable |
| 133 | `usage_PCT_FTM` | performance_context | extension | Pct free throws made; source unit: fraction. | 97.8% | 0.1322 | not inferable |
| 134 | `track_passing_AST_TO_PASS_PCT_ADJ` | creation_passing | extension | Assists to pass percentage adj; source unit: fraction. | 97.7% | 0.048 | not inferable |
| 135 | `shotloc_SHOT_MID_RANGE_FGA` | spacing_shot_style | extension | Shot mid range field-goal attempts; source unit: per_game. | 100.0% | 0.9 | not inferable |
| 136 | `track_defense_BLK` | defense | extension | Blocks; source unit: per_game. | 100.0% | 0.4 | not inferable |
| 137 | `track_rebounding_OREB` | rebounding | extension | Offensive rebounds; source unit: per_game. | 99.6% | 0.9 | not inferable |
| 138 | `track_posttouch_POST_TOUCH_PASSES` | touch_finishing | extension | Post touch passes; source unit: per_game. | 100.0% | 0.2 | not inferable |
| 139 | `usage_PCT_TOV` | performance_context | extension | Pct turnovers; source unit: fraction. | 97.8% | 0.09 | not inferable |
| 140 | `track_pullupshot_PULL_UP_FG3A` | spacing_shot_style | extension | Pull up three-point attempts; source unit: per_game. | 96.4% | 1 | not inferable |
| 141 | `defense_OPP_PTS_2ND_CHANCE` | defense | extension | Opp points 2nd chance; source unit: per_game. | 100.0% | 4.3 | not inferable |
| 142 | `track_rebounding_DREB_CONTEST` | rebounding | extension | Defensive rebound contest; source unit: per_game. | 99.6% | 0.5 | not inferable |
| 143 | `track_elbowtouch_ELBOW_TOUCH_FTA` | touch_finishing | extension | Elbow touch free-throw attempts; source unit: per_game. | 100.0% | 0.1 | not inferable |
| 144 | `usage_PCT_PF` | performance_context | extension | Pct pf; source unit: fraction. | 97.8% | 0.08325 | not inferable |
| 145 | `track_pullupshot_PULL_UP_FGA` | spacing_shot_style | extension | Pull up field-goal attempts; source unit: per_game. | 100.0% | 2.1 | not inferable |
| 146 | `ptdef_overall_D_FGA` | defense | extension | Overall defended shots: d field-goal attempts; source unit: per_game. | 99.8% | 5.26 | not inferable |
| 147 | `track_rebounding_DREB_UNCONTEST` | rebounding | extension | Defensive rebound uncontest; source unit: per_game. | 99.6% | 1.4 | not inferable |
| 148 | `track_elbowtouch_ELBOW_TOUCH_FTM` | touch_finishing | extension | Elbow touch free throws made; source unit: per_game. | 100.0% | 0.1 | not inferable |
| 149 | `usage_PCT_BLKA` | performance_context | extension | Pct blka; source unit: fraction. | 97.8% | 0.121 | not inferable |
| 150 | `track_pullupshot_PULL_UP_FG_PCT` | spacing_shot_style | extension | Pull up fg percentage; source unit: fraction. | 94.3% | 0.13 | 57.2 |
| 151 | `defense_OPP_PTS_FB` | defense | extension | Opp points fb; source unit: per_game. | 100.0% | 4.8 | not inferable |
| 152 | `usage_PCT_REB` | rebounding | extension | Pct rebound; source unit: fraction. | 97.8% | 0.1152 | not inferable |
| 153 | `track_painttouch_PAINT_TOUCH_PASSES_PCT` | touch_finishing | extension | Paint touch passes percentage; source unit: fraction. | 97.7% | 0.1465 | 74.0 |
| 154 | `usage_PCT_STL` | performance_context | extension | Pct stl; source unit: fraction. | 97.8% | 0.08125 | not inferable |
| 155 | `ptshot_0_dribbles_FGA_FREQUENCY` | spacing_shot_style | extension | Shots after zero dribbles: field-goal attempts frequencyuency; source unit: fraction. | 97.7% | 0.3075 | 398.2 |
| 156 | `track_defense_STL` | defense | extension | Steals; source unit: per_game. | 100.0% | 0.5 | not inferable |
| 157 | `usage_PCT_OREB` | rebounding | extension | Pct offensive rebound; source unit: fraction. | 97.8% | 0.1863 | not inferable |
| 158 | `track_elbowtouch_ELBOW_TOUCH_AST` | touch_finishing | extension | Elbow touch assists; source unit: per_game. | 100.0% | 0.1 | not inferable |
| 159 | `ptshot_3_6_dribbles_FGA_FREQUENCY` | spacing_shot_style | extension | Shots after three to six dribbles: field-goal attempts frequencyuency; source unit: fraction. | 95.6% | 0.166 | 413.5 |
| 160 | `defense_OPP_PTS_OFF_TOV` | defense | extension | Opp points off turnovers; source unit: per_game. | 100.0% | 5 | not inferable |
| 161 | `track_rebounding_OREB_UNCONTEST` | rebounding | extension | Offensive rebound uncontest; source unit: per_game. | 99.6% | 0.3 | not inferable |
| 162 | `track_painttouch_PAINT_TOUCH_TOV` | touch_finishing | extension | Paint touch turnovers; source unit: per_game. | 100.0% | 0.1 | not inferable |
| 163 | `ptshot_open_FGA_FREQUENCY` | spacing_shot_style | extension | Open shots: field-goal attempts frequencyuency; source unit: fraction. | 97.4% | 0.144 | 402.9 |
| 164 | `ptdef_greater_than_15ft_FGA_GT_15` | defense | extension | Defended shots beyond fifteen feet: field-goal attempts gt 15; source unit: per_game. | 99.5% | 2.41 | not inferable |
| 165 | `track_rebounding_DREB_CHANCE_PCT` | rebounding | extension | Defensive rebound chance percentage; source unit: fraction. | 96.7% | 0.082 | not inferable |
| 166 | `track_painttouch_PAINT_TOUCH_FOULS_PCT` | touch_finishing | extension | Paint touch fouls percentage; source unit: fraction. | 97.7% | 0.0625 | 74.0 |
| 167 | `ptshot_wide_open_FGA_FREQUENCY` | spacing_shot_style | extension | Wide-open shots: field-goal attempts frequencyuency; source unit: fraction. | 97.3% | 0.176 | 403.0 |
| 168 | `ptdef_2_pointers_FG2A` | defense | extension | Defended two-pointers: two-point attempts; source unit: per_game. | 99.7% | 3.362 | not inferable |
| 169 | `track_rebounding_OREB_CHANCE_PCT` | rebounding | extension | Offensive rebound chance percentage; source unit: fraction. | 96.7% | 0.117 | not inferable |
| 170 | `ptshot_tight_FGA_FREQUENCY` | spacing_shot_style | extension | Tightly defended shots: field-goal attempts frequencyuency; source unit: fraction. | 97.7% | 0.1567 | 398.7 |
| 171 | `track_defense_DEF_RIM_FGM` | defense | extension | Def rim field goals made; source unit: per_game. | 100.0% | 1 | not inferable |
| 172 | `track_rebounding_OREB_CHANCE_PCT_ADJ` | rebounding | extension | Offensive rebound chance percentage adj; source unit: fraction. | 96.7% | 0.133 | not inferable |
| 173 | `ptshot_wide_open_FG3_PCT` | spacing_shot_style | extension | Wide-open shots: three-point accuracy; source unit: fraction. | 93.8% | 0.11 | 86.9 |
| 174 | `ptdef_3_pointers_FG3A` | defense | extension | Defended three-pointers: three-point attempts; source unit: per_game. | 99.4% | 1.97 | not inferable |
| 175 | `track_rebounding_DREB_CHANCE_PCT_ADJ` | rebounding | extension | Defensive rebound chance percentage adj; source unit: fraction. | 96.7% | 0.088 | not inferable |
| 176 | `ptshot_0_dribbles_FG3A_FREQUENCY` | spacing_shot_style | extension | Shots after zero dribbles: three-point attempts frequencyuency; source unit: fraction. | 97.7% | 0.261 | 398.2 |
| 177 | `ptdef_less_than_6ft_FGA_LT_06` | defense | extension | Defended shots within six feet: field-goal attempts lt 06; source unit: per_game. | 99.4% | 2.155 | not inferable |
| 178 | `ptshot_open_FG3A_FREQUENCY` | spacing_shot_style | extension | Open shots: three-point attempts frequencyuency; source unit: fraction. | 97.4% | 0.151 | 402.9 |
| 179 | `ptdef_overall_NORMAL_FG_PCT` | defense | extension | Overall defended shots: normal fg percentage; source unit: fraction. | 96.4% | 0.019 | not inferable |
| 180 | `ptshot_wide_open_FG3A_FREQUENCY` | spacing_shot_style | extension | Wide-open shots: three-point attempts frequencyuency; source unit: fraction. | 97.3% | 0.173 | 403.0 |

[Frozen manifest](feature_sets.json) · [Feature cards](feature_cards.csv) · [All 507 decisions](candidate_audit.csv)
