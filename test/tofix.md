# Review of the new refactor

Findings below are from actually compiling/running the code (not just reading
it), unless noted otherwise.

## 1) `split_stages`/`RolloutData` via `discretise` — FIXED

Two independent bugs blocked this path entirely; both are now fixed.

- `EvaluationPoints.jl:55` called `split_stages(a,data)` — `RolloutData`
  first, data second. Both defined methods (`DataInterface.jl:91` and
  `:106`) take `(data::AbstractData/AbstractVector,a::RolloutData)` — data
  first. Plain argument-order swap, guaranteed `MethodError`.
  **Fixed** (by the user): now reads `split_stages(data,a)`.
- Even before that, if `a.data` is a `FeatureBundle`, `EvaluationPoints.jl:54`'s
  `discretise(a.data,x)` dispatches to the generic
  `discretise(a,x) = dataset(interp(a,x))`, and `interp(::FeatureBundle,x)`
  (`EvaluationPoints.jl:91`/`:135`) did `map(f->interp(f,x), b.bundle)` where
  `b.bundle::NTuple`. `map` over a `Tuple` returns a `Tuple`, and every
  `dataset` method is declared on `AbstractArray`. `Tuple <: AbstractArray`
  is `false` (checked directly), so `dataset` had no applicable method either.
  **Fixed** (here): wrapped both occurrences in `collect(...)`, so
  `interp(::FeatureBundle,...)` now returns a `Vector{<:AbstractArray}`.
  Checked directly: `collect(map(...))` on a tuple of arrays gives a
  `Vector{Vector{...}}`, which `isa AbstractArray{<:AbstractArray}` — `true`,
  vs `false` for the bare tuple.

## 2) Does `BipartiteGraph` do what was suggested — FIXED (Graphs.jl dropped entirely)

Rather than patch `BipartiteGraph`, the whole `Graphs.jl` dependency was
dropped. `GraphsInterface.jl` is now a from-scratch `AbstractGraph`: a plain
edge-list `WeightedGraph{Ti,Tv}` (`src_ids`,`dst_ids`,`weights`,`n_src`,
`n_dst`), with `num_vertices`/`num_src_vertices`/`num_dst_vertices`/
`num_edges`/`get_src_ids`/`get_dst_ids`/`get_edge_weights` as the whole
interface, plus `has_edge`/`outneighbors`/`inneighbors`/`out_weights`/
`in_weights` generically on top. `build_graph(in_coords,out_coords=in_coords)`
is now a single function (self graph by default, bipartite when
`out_coords` differs), using the `cmax`-scaled radius tolerance from #6.
`NystromSubgraph`/`induced_subgraph` are reimplemented directly on the
triplet (no `Graphs.induced_subgraph` needed). `Graphs`/`GNNGraphs`'s
`Graphs` entry removed from `Project.toml`.

Verified by rewriting `test/graphs.jl` against the new API end to end
(3524 assertions passing: self-graph self-loops/degree, bipartite
src≠dst including a destination set larger than the source set,
`NystromSubgraph`/`induced_subgraph` correctness *and* completeness,
`InducedMeasure`/`gather_data`/`scatter_data`/`attention`, all four
`MPRule`s), plus a direct `IntegralKernel`/Lux forward pass through a
`GraphMeasure`.

This also surfaced and fixed three more pre-existing bugs blocking that
whole path, independent of the `Graphs.jl` removal itself:
- `InducedMeasures.jl`'s `compute_weights(cache::GraphCache)` asserted
  `maximum(deg) == num_vertices(cache)` — true only for a complete graph,
  so it failed on every real (sparse) graph. Every self graph from
  `build_graph` has every vertex self-connected, so the right invariant is
  `minimum(deg) >= 1`; fixed to that.
- `GraphMeasure`'s type alias required `weights::B<:AbstractVector`, but
  `compute_weights(cache::GraphCache)` returns a reshaped
  `(1,num_vertices,1)` array for broadcasting in `_integration` — never an
  `AbstractVector` — so no `InducedMeasure` built from a graph ever actually
  matched the `GraphMeasure` alias, and `num_vertices`/`get_src_ids`/etc.
  had no method. Loosened the bound to `<:AbstractArray`.
- `IntegralKernels.jl` still referenced `measure_state`, `FESpaceMeasure`,
  `MultipleMeasure`, `_gather_data_last`, `_integration_last` and `blockwise`
  — all removed by the `InducedMeasures.jl` rewrite, which blocked
  compilation outright. Added back a trivial `measure_state(::InducedMeasure)
  = nothing` default (so `IntegralKernel` always takes the plain
  `gather_data`/`integration` path) and deleted the dead Reactant
  edge-last fast path and the `MultipleMeasure` `attention_integral`
  overload that depended on those removed names. Rebuilding that fast path
  against the new `IntegralMeasure`/`GraphMeasure` is a separate, follow-up
  task, not attempted here.

Old content, no longer accurate, kept for context:

Built one directly and it doesn't work even mechanically:

```
nv(bg) ERRORED: FieldError(BipartiteGraph{...}, :fadjlist)
ne(bg) ERRORED: FieldError(BipartiteGraph{...}, :ne)
```

`BipartiteGraph` (`GraphsInterface.jl:225`) subtypes `AbstractSimpleGraph`,
which gives it generic `nv`/`ne`/`edges` fallbacks that reach for
`g.fadjlist`/`g.ne` directly — fields it doesn't have (only `badj` is
forwarded). `num_vertices(cache::GraphCache) = nv(cache.graph)` calls exactly
this on the stored `BipartiteGraph`, so any `GraphMeasure` built from one is
currently unusable.

More importantly, `build_bipartite_graph` (`GraphsInterface.jl:347`) isn't
actually bipartite — it calls `build_graph` (the **self**-proximity radius
search) separately on `in_coords` and `out_coords`, then `GraphCache` zips
their edge lists positionally. There's no cross src↔dst distance computation
anywhere. With 3 in-points and 2 out-points on a line:

```
in_graph edges:  7 edges (incl. self-loops: 1=>1, 2=>2, 3=>3)
out_graph edges: 4 edges
```

`GraphCache`'s own `@check length(src_edges)==length(dst_edges)` (7≠4) fails
immediately, and even when counts coincidentally match, pairing edge `k` of
one self-graph with edge `k` of the other is physically meaningless — a src
id and a dst id with the same number refer to unrelated points once merged
into one vertex-indexed array for `gather_data`/`scatter_data`. Needs a real
cross-tree query (`BallTree` over `in_coords`, queried from every
`out_coords` point) plus a combined/offset vertex numbering, not two
independent self-graphs.

## 3) `ProjectionLoss` — won't even compile, and the surviving definition is the one you want

`NeuralProjections.jl:346` and `:352` define
`Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)` **twice**. Hard precompile
error ("Method overwriting is not permitted"), confirmed — this is literally
what's fatally blocking compilation once the issues below are fixed. Delete
one.

Which one to keep: the *second* definition matches explain.md's fix (`eᵀXe`
energy norm, not `‖Xe‖²`). Traced it by hand:
`proj_normed_ep = scatter(+, gather(e,cols).*vals, rows)` builds exactly
`X*e` (vertex-indexed), and `sum(proj_ep .* proj_normed_ep)` is
`Σ_k e_kᵗXe_k` — the correct energy norm, averaged by `/K`. The *first*
definition is just `Lux.unsafe_apply_loss(MSELoss(),proj_ŷ,proj_y)` — plain
MSE on the projected values, ignoring `X` entirely. Keep the second, delete
the first.

## 4) `InducedMeasure` — structurally plausible, but `IntegralMeasure` is broken

This matches what you already suspected ("failing to cache the
projection-related things") but it's not a caching gap — the accessors are
just wrong. `IntegralMeasure` is `InducedMeasure{A,<:NeuralProjection,Nothing}`
(`InducedMeasures.jl:141`), i.e. `weights` holds a whole `LinearProjection`
object (space+points+sparse `projection`+dirichlet), not a sparse matrix. But
`num_vertices`, `get_edge_weights`, `get_src_ids`, `get_dst_ids` all call
`size(...,1)`/`nonzeros(...)`/`findnz(...)` directly on `get_weights(meas)`
— i.e. on the `LinearProjection` struct itself, which has no such methods.
`compute_weights(proj::NeuralProjection) = proj` (`:40`) never unwraps
`.projection`. Every one of those accessors will throw on any
`IntegralMeasure`. They need `get_weights(meas).projection` wherever a bare
sparse matrix is expected.

Also: `compute_weights(graph::AbstractGraph)` is defined **twice**
(`InducedMeasures.jl:49` and `:63`) — another hard method-overwrite, on top
of #3's. The first (dead, shadowed) version references an undefined `f`
instead of its own parameter `graph` — harmless only because it's shadowed,
but it's also the one that's semantically *right*: it reproduces the old
per-vertex inverse-degree weighting, shaped `(1,nv,1)`. The *surviving*
second definition computes per-**edge** normalized weights (length
`ne(graph)`, no reshape) — and `_integration(::GraphMeasure)` does
`scatter_data(a,meas) .* w` where `scatter_data`'s output is vertex-shaped
`(d,nv,1)`. Shape mismatch between a vertex-indexed array and an edge-length
vector; once the duplicate-method error is resolved by deleting one, keep
the *first* (fixing `f→graph`), not the second, or mean-aggregation breaks.

Does it address explain.md's point 5 (separate src/dst)? Partially,
structurally: `InducedMeasure(rule,graph::AbstractGraph)` doesn't care
whether `graph` is self- or bipartite, so the *shape* of the API is right.
But since `BipartiteGraph` isn't functional yet (#2), the graph-side src≠dst
case doesn't work in practice; and there's no src≠dst equivalent on the
quadrature/`IntegralMeasure` side at all — `L2Projection`/`NeuralProjection`
are built on a single `EvaluationPoints`, so there's nowhere yet to plug in
"integrate over quadrature points, read out at different query points" for
the FE-measure case.

## 5) `neural_operator(input, points, projection=nothing)` — reasonable, two things to settle

The three-argument shape is a natural fit for what's already here
(`discretise(input,points)` → normalize → chain → optionally
`interpolate(projection,output)`), and matches explain.md's own sketch
almost exactly. Two gaps worth deciding before committing to it:

- For a kernel/graph operator, correctness also depends on the **measure**
  matching `points` — `replace_measure` exists precisely because the trained
  chain's kernel carries its own `InducedMeasure`. Either document that
  callers must `replace_measure` first when `points` differs from training,
  or fold a measure/graph argument into the same call so it's one step
  instead of two.
- `interpolate` only has a method for plain `AbstractData`
  (`NeuralProjections.jl:225`) — no `TwoStageBuckets` overload, so "pass a
  `RolloutData` in, get an `FEFunction` out" doesn't have an obvious
  single-`FEFunction` answer for a rollout (you'd want one per
  cluster/stage, or a sequence). Worth deciding whether `interpolate` should
  broadcast over `TwoStageBuckets` before locking the signature in.

## 6) Radius tolerance — the `cmax`-scaled version is correct; the current one is not

The whole point of the tolerance is to absorb the rounding error in
`norm(coord-neighbor)`, which scales with the **magnitude of the
coordinates**, not with the magnitude of `radius`. `eps(r)` only bounds error
in representing `radius` itself — if the mesh sits far from the origin
(coordinates ~10³) while `radius~1`, `eps(radius)` is many orders of
magnitude too tight and you're back to the exact bug the comment is trying
to avoid. The `cmax = maximum(norm,coords)` version scales the tolerance by
the actual coordinate magnitude, which is the right quantity. Use that one.
(Minor: `isempty(coords) ? zero(rf) : maximum(norm,coords)` degrades
gracefully to `eps(rf)` alone when `cmax≈0`, so no extra guard needed.)

## Other note: the pasted `_check_measure`/`_space_kind` — not compatible with the new design

Can't be reinstated as-is: `get_space(meas)` no longer exists on
`InducedMeasure` (fields are now `rule,weights,metadata` — only
`get_weights`/`get_message_rule` are exposed), and `DiscreteSpace`/
`MultipleSpaces` are the types that were deleted. A same-kind check for the
new `InducedMeasure` would need to compare something else — e.g.
`typeof(metadata)` (`Nothing` vs `GraphCache`, i.e. `IntegralMeasure` vs
`GraphMeasure`) and, when `weights isa NeuralProjection`, maybe the
projection's `.space`. Worth drafting once #4's `IntegralMeasure` accessors
are actually fixed, since right now there's nothing stable on that path to
compare.

## Process note

`IntegralKernels.jl` still references `FESpaceMeasure` and `MultipleMeasure`
(around lines 159 and 434), both removed by the `InducedMeasures.jl`/
`DiscreteSpaces.jl` rewrite — that's the actual wall currently stopping the
package from loading at all, before even reaching #3/#4's method-overwrite
errors. The one unambiguous typo (`BipartiteGraph`'s `Ti`→`Ta`,
`GraphsInterface.jl:225`) is already fixed (independently, on both sides).
`IntegralKernels.jl`'s stale references were left alone, since resolving
them means deciding what multi-field/`MultipleSpaces` support looks like
under the new measure.
