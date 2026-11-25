# Independent domain review of curated player features

This review checks basketball meaning, source limitations, and semantic redundancy.
Feature reliability and the initial list are to be determined using the existing
chronological training profiles only. No dev/test outcomes or fitted prediction
importances enter the domain review. The same feature lists should be used for
both whole-game split policies.

## Feature count

**180 is a reasonable candidate ceiling, not an established optimum.** The
earlier 507-feature matrix contains many metadata copies, sparse measurements,
and algebraically related statistics. It also contains genuinely different
offensive, defensive, physical and role measurements. A nested 120-feature core
and 180-feature extension can test whether the additional detail helps dev BCE.
Neither count should be reached by relaxing declared quality thresholds simply
to fill a quota. Final count/model recommendations must use dev performance,
with the test evaluation reserved for the frozen comparison.

"Unique" should mean that aliases, repeated metadata, deterministic complements,
and near-duplicate measurements are controlled. It should not mean that every
pair of features must be statistically independent. Shot frequency and shooting
accuracy, for example, describe different concepts even when correlated.

## Domain priorities

| Domain | Preferred existing measurements | What they can support | Limit |
| --- | --- | --- | --- |
| Size and physical/role context | Height, weight, one age, position flags, offensive and defensive average movement speed | Size/mobility composition and possible role compatibility | These do not measure wingspan, vertical leap, strength, maximum speed, or agility. Average movement depends on role and possessions. |
| Opportunity and reliability | One games-played field, minutes/game, profile-presence and missing-fraction indicators | Distinguish role/opportunity and uncertain previous-season measurements | Exposure is not itself ability; missing rookie profiles remain uncertain. |
| Shooting and spacing | Reliable three-point accuracy plus catch-and-shoot, corner and above-break attempt volume/frequency; assisted shot shares | Creator–shooter and interior–perimeter complementarity hypotheses | Per-game volumes depend on minutes; sparse location percentages need adequate attempts. |
| On-ball creation and playmaking | Drives, drive passing share, potential/secondary assists, pass conversion, touches and time/dribbles per touch | Ball-handler–finisher, creator–shooter, and possession-sharing hypotheses | Assists depend on teammates making shots and on the assigned role. |
| Screening and off-ball work | Screen assists, offensive box-outs, catch-and-shoot activity, passing without extended possession | Screener–handler and off-ball support hypotheses | Screen-assisted points overlap strongly with screen assists and teammate shooting. |
| Interior scoring | Restricted-area attempts/accuracy, paint/post/elbow touches and well-supported efficiency | Rim pressure and interior/spacing compatibility | Do not retain an unreliable percentage merely because the play type is interesting. |
| Rebounding | Separate offensive/defensive chances, contested share, deferred chances, adjusted conversion and distance | Rebounder–box-out and offensive/defensive balance hypotheses | Total rebounds and several tracking totals duplicate their components. |
| Rim and perimeter defense | Rim attempts defended plus reliable efficiency, contested 2/3-point shots, deflections, steals and blocks | Rim protection, pressure and coverage-role hypotheses | Matchup assignment, opponent quality and teammate help affect these measurements. |
| General individual production | A compact per-possession box-score/rate basis, usage, turnover control and selected aggregate summaries | Overall production and efficiency context | On-court ratings and PIE are context-dependent summaries, not isolated causal player effects. |

These are **candidate complementarity cues**, not directly measured player-pair
synergy. Individual features do not establish that one player improves another's
effectiveness. The comparison of additive and interaction-capable models is
needed to test whether lineup dependencies provide additional predictive value.
Even an interaction gain would be an association under this observational data,
not a causal substitution effect.

## Semantic redundancy checks

- Retain one canonical age and games-played measurement; do not count endpoint
  copies as new basketball attributes.
- Avoid feet/miles versions of the same distance and overall distance when
  offensive/defensive components already provide the same information.
- Avoid keeping both two-point and three-point attempt shares when they form
  a complete complementary pair.
- Avoid retaining both assisted and unassisted versions of a complete shot
  share. One side already identifies the other.
- Control made/attempt/accuracy triples and points/shot-made identities; rounding
  differences do not make these independent abilities.
- Prefer a compact offensive/defensive rebounding basis over adding combined
  total versions of every component.
- Treat estimated, standard and `sp_work` ratings as alternative estimates,
  rather than three independent player skills.

## Reliability checks

Coverage should be calculated among available prior-season profiles separately
from completely missing previous-season profiles. Raw observed IQR, distinct
values, point-mass dominance, clipped variation and attempt exposure matter.
Normalized standard deviation alone is insufficient: standardization can give
a noisy measurement unit variance without making it informative.

The 30-minute overall profile threshold is not an attempt-count guarantee for
every shot/touch split. The old 55-feature reliability flags are useful declared
quality priors, but the new cards must expose current training coverage and
variation. Annual instability can reflect real role changes as well as sampling
noise; it should not be described as definitive proof that a feature is invalid.

Source names and units are taken from the local NBA feature manifest and audited
catalog. Definitions can be cross-checked in the
[official NBA glossary](https://www.nba.com/stats/help/glossary).

## Final selected-list review

**Approved for the frozen predictive comparison.** Independent checks of the
revised generated manifest and cards confirm:

- Exactly 120 and 180 distinct names, with the 120 core nested in the 180 set.
- At least 90% observed coverage among available chronological-training profiles
  for every selected feature, and no retained predeclared reliability flag.
- One age and games-played source, retained physical/movement context, and all
  three position flags. The position flags are genuinely multi-label: training
  profiles include guard–forward and forward–center combinations, so they are
  not a redundant three-way one-hot encoding.
- The core includes screen assists, potential and secondary assists,
  catch-and-shoot three-point attempts, drive passing share, rim attempts
  defended and rim conversion, offensive/defensive box-outs and rebound roles.
- Units agree with the corrected source catalog. In particular,
  `track_drives_DRIVE_PTS_PCT` is points per drive, not a bounded percentage.
- Annual opportunity estimates respect the denominator's scale. For example,
  `advanced_FGA` is already a season count: the effective-field-goal percentage
  card reports median 403 attempts rather than multiplying it by games again.
- Defended-shot normal percentages are identified as opponent baselines;
  assisted-shot shares and team-relative usage shares are distinguished.
- No complete prespecified sum/product/complement identity group remains.
  Only three of the four defender-distance shooting-frequency bins are retained.
  Drive/touch rate–volume triples, total contested shots, overlapping rebound
  counters, and defended-shot count/frequency triples were removed or reduced
  to a smaller basis during review.

The initial draft did contain redundant rate–volume triples not detected by a
pairwise correlation threshold. Independent training-data reconstruction showed
that most residual variation was rounding: for example, the total contested-shot
count reconstructed from its two-/three-point components had residual standard
deviation about 0.22% of the original standard deviation. The tracking-points
count reconstructed from touches times points per touch had about 0.48%. These
findings justified the explicit identity checks in the revised selection.

The 180-feature extension particularly expands shooting context (46 features
versus 15 in the core) and defense (27 versus 14). That is additional detail,
not evidence that 180 is predictively superior. The predeclared dev comparison
should determine whether it is worth retaining. Related measures, shared
denominators and contextual basketball relationships remain; the set is not
claimed to contain 180 statistically independent or causal mechanisms.

Median event exposure is a column-level quality screen, not a guarantee that
every player's percentage is measured precisely. Attempt estimates derived
from rounded per-game values remain approximate, and absent prior-season
profiles still require imputation.
