# Stint margin with outer-product feature attention

This compares two ways to weight the 4,096 feature products inside each player pair. Both models predict the home-minus-away point margin from a frozen ridge rate plus learned teammate and opponent corrections.

- **Uniform feature weights.** Each product `h_i[a] × h_j[b]` gets the same gain of 1.
- **Learned feature attention.** Each encoded coordinate gets a trainable tag. The coordinate value and tag pass through query and key MLPs. For a pair, the 64 queries and 64 keys produce 4,096 dot products, scaled by the square root of the query width. A softmax across all cells gives their weights. Multiplying by 4,096 gives an average gain of 1, matching the uniform model’s scale.

Both models use a shared 507 → 64 → 64 GELU player encoder. A bank of 64 learned rank-four projection matrices maps the weighted products to a 64-dimensional pair vector. Teammate and opponent pairs share this projection bank and use separate 64 → 32 → 16 → 1 MLPs with GELU hidden activations. Teammate scores average both player orders and pool the 10 pairs per team. Opponent scores subtract the two orders and average across 25 pairs. Both models pool pairs with equal weights.

The data contain six seasons of stints, 507 same-season final statistics per player, and realized stint lengths. The chronological train, development, and test sets hold out entire games. The neural models share the same training order, which shuffles games and keeps their stints close together in minibatches. Training ridge offsets also hold out whole games. The model multiplies the total rate by minutes and applies Huber loss to the point-margin error divided by `sqrt(max(minutes, 1))`.

## Run

```sh
.venv/bin/python -m experiments.stints_outer_product_attention.run \
  --output-dir experiments/stints_outer_product_attention/outputs/chronological_seed42
```

The default run keeps all positive-duration stints. Use a new output directory for each run. The output includes the selected checkpoints, a loss plot, metrics by duration, and paired bootstrap intervals across test games. Winner accuracy compares margin signs for stints with a nonzero actual margin.
