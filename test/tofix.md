# Review of the new refactor

Findings below are from actually compiling/running the code (not just reading
it), unless noted otherwise.

## 6) Full test rewrite (`poisson.jl`/`projections.jl`/`heat_equation.jl`/`stokes.jl`) + `measure_state`

Rewrote and *ran* (not just compiled) `test/poisson.jl`, a new
`test/projections.jl`, and `test/heat_equation.jl` end to end, on the real
Lux/Reactant/Enzyme training pipeline. This surfaced and fixed a long chain
of bugs, each confirmed by an actual run before and after:

- **`InducedMeasure(space::FESpace)` never called `compute_weights` at
  all.** `InducedMeasure(rule::MPRule,weights) = InducedMeasure(rule,weights,
  nothing)` (untyped second argument) is *more specific* than the
  `args...` catch-all for any single-argument call, so `InducedMeasure(test)`
  treated `test` itself as "the weights", skipping `compute_weights`
  entirely. Confirmed directly: `meas.weights === test`. Fixed by
  constraining that method to `weights::AbstractArray`.
- **`compute_weights(space::FESpace) = assemble_operator(L2(),space)`
  doesn't work**: `assemble_operator(a,feop)` needs an FE *operator*
  (`get_trial(feop)`/`get_test(feop)`), not a bare `FESpace`. The actual
  two-space entry point is `RBSteady._assemble_operator(a,U,V)`; for a norm
  matrix `U=V=space`. Same issue in `ProjectionLoss`/`L2Projection`'s
  `assemble_operator(style,space)` calls.
- **`IntegralMeasure`'s type alias didn't match what it's built from**:
  declared `<:NeuralProjection`, but every real constructor produces an
  `AbstractSparseMatrix`; fixed the alias. Same class of bug as `GraphMeasure`'s
  `<:AbstractVector` (fixed earlier this session) vs. the `(1,nv,1)` array
  `compute_weights` actually returns.
- **`IntegralStyle`/`_coord_dims` had no way to know the point dimension.**
  `_coord_dims(style::IntegralStyle) = get_coords(get_space(style.measure))`
  called a `get_space` accessor `InducedMeasure` doesn't have (it only
  carries `rule`/`weights`/`metadata` now, no reference to the points/space
  it was built from). Added a `coord_dims::Int` field to `InducedMeasure`,
  defaulted from `num_point_dims(get_triangulation(space))` when building
  from an `FESpace` and a keyword elsewhere; `_coord_dims` just reads it.
- **`get_lumped_mass`/the non-lumped mass path were sized `nfree`, not
  `num_dofs`.** `build_projection`'s output has one row per dof (free +
  Dirichlet, via `_to_mf_dof`'s convention), but `assemble_vector`/
  `assemble_matrix` only ever cover the `nfree` free dofs — `M\P` then fails
  outright (`DimensionMismatch`) or (worse) silently divides by a
  wrong-sized/misaligned diagonal. Pad `M` to `num_dofs(space)` with `1` on
  the Dirichlet rows (never actually read downstream, since `FEFunction`
  only indexes `free_values` up to `nfree`).
- **`get_lumped_mass`'s own body referenced an undefined `v`**
  (`∫(v)dΩ` instead of `v -> ∫(v)dΩ`) — this one method-level bug alone
  meant `L2Projection(...;lumped=true)` (the default) never worked for *any*
  input.
- **Float64 silently leaking into an otherwise all-`Float32` (`TData`)
  pipeline**, three separate places, each only visible once real training
  ran, not from reading the code: the FE mass matrix
  (`compute_weights(::FESpace)`), `dataset`'s generic scalar fallback
  (`reshape(a,...)` without casting), and `L2Projection`'s non-lumped mass.
  A Float64 weight anywhere upstream promotes every downstream broadcast,
  and the trained network's own output silently becomes Float64.
- **`\` on a real (non-lumped) FE mass matrix needs a dense RHS.** Julia's
  sparse `\` auto-wraps a symmetric matrix in `Hermitian` to use CHOLMOD,
  which doesn't support a sparse right-hand side; `build_projection`'s output
  is cheap to densify (one column per point) instead.
- **Non-lumped `L2Projection` found a genuine numerical-modelling trap**:
  the default `lumped=true` row-sums the mass matrix (valid only because
  order-1 Lagrangian basis functions are non-negative, so `∫φᵢdΩ>0`); for
  **P2+** elements this breaks (`∫φᵢdΩ` can be ~0 or negative for
  individual higher-order shape functions, confirmed: `M`'s diagonal had an
  entry of `-3e-18`), blowing the "projection" up to ~1e19. Not a bug to
  silently patch — `lumped=false` (the real mass matrix) is simply required
  for order ≥ 2 target spaces; documented and tested in
  `test/projections.jl`.
- **`CellPoints` never actually flattened its (cell, point) nesting.**
  `collect1d(a) = [a[i] for i in 1:length(a)]` (Gridap's own definition) only
  materialises a lazy array — it does not flatten nested structure. So
  `get_points(x::CellPoints)`, `interp(::Function,::CellPoints)` and
  `interp(::CellField,::CellPoints)` were all returning one entry **per
  cell**, not per point (confirmed directly: a 6×6 mesh with a 2×2
  quadrature rule gave `num_points == 36`, not `144`). Silent everywhere
  `CellPoints` wraps a nodal/DG dof basis with exactly one point per cell
  (`poisson.jl`'s own `test` never hit this), but wrong for any real
  quadrature measure or multi-point-per-cell case. Fixed `get_points`/
  `interp(::Function,...)` with `reduce(vcat,...)` (genuine flattening); a
  **parametric** `CellField`'s per-cell evaluation has an entirely different
  (transposed) shape again — one `ParamBlock` *per cell*, param-indexed,
  each entry itself a vector over that cell's points — so it needed its own
  `flatten1d` dispatch to transpose (cell,param,point) into the
  (point,param) layout every `dataset` method expects.
- **`get_diri_values`'s parametric path was dead code.**
  `similar(dv,TData,ndofs)` with a parametric `dv` (a `ConsecutiveParamVector`)
  and a scalar `dims` just gives a plain `Vector` (Julia's generic `similar`
  fallback), so the dedicated `_get_diri_values!(::ConsecutiveParamVector,...)`
  method never actually got dispatched to; the generic one ran instead and
  tried to `convert` a whole per-dof parameter vector into one `Float32`
  scalar. Added a `_diri_vals_cache` dispatch that allocates a matching
  `ConsecutiveParamArray` when `dv` is parametric.
- **`_interpolate`'s free/Dirichlet value "kind" didn't match.**
  `Px = a.projection*x |> ConsecutiveParamArray` unconditionally wraps the
  free values as parametric, but a **non-parametric** target space's own
  `get_dirichlet_values` stays a plain `Vector` — Gridap's `FEFunction`
  requires both to be the same *kind* of container, not just the same
  eltype. Added `_match_param_kind` to wrap only when the Dirichlet values
  are themselves parametric, and flatten back to a plain vector (checking
  `K==1`) otherwise.
- **`split_stages` (both methods) had the wrong output-sample indexing.**
  The `(data::AbstractData,a::RolloutData)` method used a *time*-axis index
  (`stage_time`, 0..T) as if it were an *output-sample* index — confirmed via
  a real 6-param, 5-cluster rollout (`DimensionMismatch: tried to assign
  4×30×12 array to 4×30×1`). Rewrote it around the actual layout
  (`TransientParamFunction` evaluation is time-major: cluster `c`'s block is
  `cluster_size*nparams` wide, itself time-major-then-param), splitting each
  cluster's block into its two stage-halves and writing them to the
  `(c-1)*nparams+1:c*nparams` output samples, matching `RolloutData`'s own
  documented convention. The `(data::AbstractVector{<:AbstractData},
  a::RolloutData)` method (for a `TransientParamFESolution`) had two more
  bugs: its local time index `it` used `stage_size` where it needed
  `cluster_size` (silently colliding across clusters) and didn't
  distinguish stage 1 from stage 2 at all (the already-computed, correct
  `ids1`/`ids2` were computed and then ignored); and `similar(data,dims)` on
  a `Vector{<:AbstractData}` allocates an array *of* `AbstractData` elements
  (its own eltype) instead of a plain numeric array. Fixed all three.
- **`discretise(a::TransientParamFESolution,x)` iterated the wrong
  thing.** Iterating a `TransientParamFESolution` yields `(time,FEFunction)`
  pairs, not bare `FEFunction`s; `map(ah -> discretise(ah,x), a)` was
  calling `discretise` on the whole tuple, which has no `interp` method.
  Fixed to destructure `(t,ah)`.
- **`MultiLayerPerceptron`'s `build_model` used `size(inputs,1)` directly**,
  which has no method for a `TwoStageBuckets` (rollout training) — only
  `dimension(...)` is defined for both. Fixed to match the
  `KernelNeuralModel`/`_in_dims` convention already used elsewhere.

All of this is now exercised for real: `test/poisson.jl` (3 kernel
discretisations: FE mass matrix, GNO, FNO — trained and solved, loss
decreasing each time), `test/projections.jl` (cross-mesh + higher-order
loss, quadrature points as evaluation points with a GNO and `NoProjection`
raw output, a DG/non-conforming space with an exact nodal round-trip,
exact `∘`-composition between two different meshes, and `L2Projection`
exactness left as a documented `@test_broken` — see below), and
`test/heat_equation.jl` (full rollout training + autoregressive online
solve on a GNO).

**Known, documented limitation**: `L2Projection` is not actually a
quadrature-weighted L2 projection. `build_projection` (shared with the nodal
`Projection`) matches each dof to the single point exactly coincident with
its own node (a 0/1 indicator match) — there is no `wⱼ` (quadrature weight)
anywhere in it, unlike explain.md's own spec (`B_ij = ∫φᵢ δ_{xⱼ} wⱼ`).
So `M⁻¹P` is not a real L2 projection unless `points` happens to make the
indicator-matching coincide with a weighted quadrature rule (it doesn't, in
general) — confirmed directly: projecting a degree-2 polynomial exactly
representable in an order-2 space, through its own nodal points, does *not*
reproduce it (`@test_broken` in `test/projections.jl`). Fixing this properly
needs a dedicated, quadrature-weight-aware `B` matrix constructor, which is
a separate, larger task from everything else in this section.

**Multi-field (`test/stokes.jl`) — not implemented, confirmed why**:
`EvaluationPoints(::MultiFieldFESpace)` has no method at all (falls through
to the abstract stub) — confirmed by trying it directly. Your own
suggestion ("the spaces involved in the projections should be single-field")
is the right shape for the *projection* step (project each field separately,
using its own `Projection`/`L2Projection` on its own `SingleFieldFESpace`),
but that alone doesn't close the gap: the kernel **measure** still needs
*one* combined point cloud/channel layout shared across both fields (the
old, deleted `join_spaces`/`MultipleSpaces` machinery did exactly this —
stitching several local coordinate spaces into one global vertex/channel
space with an explicit block offset). Rebuilding that combined-measure
layer for the new `EvaluationPoints`/`InducedMeasure` design is a
genuinely separate, larger piece of work, not a one-off fix alongside the
single-field projection trick — left for a follow-up, as agreed.

**`measure_state` (the Reactant-precomputed-state fast path) — not restored,
but concretely plannable**: `IntegralKernels.jl`'s edge-last
`_gather_data_last`/`_integration_last` fast path (and the `_apply_kernel`
specialisation, `EdgeDataCache`, `_get_edge_input_last` that used it) were
deleted earlier this session as dead/broken code referencing names removed
by the `InducedMeasures.jl` rewrite (`FESpaceMeasure`, `MultipleMeasure`,
`measure_state` itself). Restoring it is well-scoped now that `GraphCache`/
`IntegralMeasure` are stable: add `measure_state(meas::GraphMeasure)`/
`measure_state(meas::IntegralMeasure)` returning a `NamedTuple` of
`src_ids`/`dst_ids`/`edge_weights`/`weights` (exactly what `GraphCache`/
`findnz` already expose), then reinstate `_gather_data_last`/
`_integration_last` and the `_apply_kernel` specialisation against those two
measure types (dropping the old `FESpaceMeasure`/`MultipleMeasure` cases
entirely, since multi-field support isn't there yet either). Did not
implement this in the same turn as everything above — happy to do it next
if wanted.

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

## 5) `neural_operator`/`solve` in `NeuralOperators.jl` — FIXED, verified end to end

`reduced_operator`/`neural_operator`/`Algebra.solve`/`fetch_data_and_stats`/
`fetch_data_from_stats` were wired to the deleted `AbstractInputSpace`/
`AbstractOutputSpace` types, with call sites that didn't even match the
(stale) method signatures (wrong arg counts, an undefined `ic` variable in
`RolloutNeuralSolver`'s `solve`). Rewritten around `EvaluationPoints`/
`discretise`, matching `docs/literate/poisson.jl`'s own (not-yet-updated,
but already-intended) usage `neural_operator(solver,features(μ_train),
uhμ_train,points)`/`solve(solver,op,features(μ),points)`:

- `reduced_operator` renamed into `neural_operator` (it was never exported
  under that name — `NonlinearROMs.jl` only exports `neural_operator`, which
  explain.md's own sketch uses for the fresh-training entry point too).
  `neural_operator(solver,old_op::NeuralOperator,input,output,points)` is a
  second method of the same function (not a separate name), reusing
  `old_op.stats` instead of recomputing fresh normalisation stats — but it
  does **not** warm-start the trained weights (`build_model` still
  initialises fresh parameters); flagging that explicitly since the name
  suggests otherwise.
- New `fetch_input(solver,input,points::EvaluationPoints)`: the shared glue
  — `discretise(input,points)` for the features, `dataset(points)`
  (`points`' own coordinates) broadcast to the same number of samples via
  `repeat` (needed because `cat(;dims=1)` inside `_merge_data` requires
  matching sizes on the other axes, and coordinates start out shared across
  all `K` samples with `K=1` on the sample axis) — then handed to the
  solver's existing `DataFormatter`/`fetch_data` machinery unchanged.
- `fetch_data_and_stats(solver,input,output,points)` / `fetch_data_from_stats
  (solver,input,points,stats)` rebuilt on top of `fetch_input`: everything
  else (`Normalisation`/`Score`/`TwoStageBuckets` handling in `Utils.jl`) was
  already generic enough to need no changes — `discretise` returning a
  `TwoStageBuckets` for a `RolloutData` input/output falls straight through
  the existing dispatches.
- `RolloutNeuralSolver`'s `Algebra.solve` restored the `initial_output`
  argument it was missing (the undefined `ic`), `discretise`d the same way.

Verified live, not just read: built an actual steady parametric Poisson
problem (`GridapROMs`/`ParamSpace`/`ParamFunction`/`LinearParamFEOperator`,
matching the tutorial's own setup), trained a `MultiLayerPerceptron` via
`neural_operator(solver,features(μ_train),uhμ_train,points)` for real
(loss dropped 0.58→0.46 over 20 epochs on the actual Lux/Reactant/Enzyme
pipeline), ran `solve(solver,op,features(μ_test),points)` online and got a
correctly-shaped, NaN-free prediction matching the reference's shape, and
confirmed the continue-training variant reuses `op.stats` (`===`, not just
`==`). This also caught and fixed two more bugs surfaced only by actually
running it:
- `interp(b::FeatureBundle,x::NodalPoints/CellPoints)` had been edited back
  and forth between returning a `Tuple` (`map` over `b.bundle::NTuple`) and
  a `Vector` (wrapped in `collect`) across this session, out of sync with
  whichever `dataset` feature-bundle signature was live at the time. Settled
  on `Tuple` (plain `map`, no `collect`) to match the currently-live
  `dataset(a::Tuple{Vararg{AbstractArray}})`/`dataset(a::Tuple{Vararg
  {AbstractArray{<:ParamBlock}}})` signatures.
- Those two `Tuple`-typed `dataset` methods called `testitem(a)` on `a`
  itself (the outer `Tuple`) to get a representative bundle element —
  `testitem` has no method for a plain `Tuple` (it's a Gridap utility for
  `AbstractArray`s, including lazy ones). Fixed to `first(a)`, which is
  what the code actually wanted (a representative element of the Tuple,
  not of some lazy array).

## 5 (old)) `neural_operator(input, points, projection=nothing)` — reasonable, two things to settle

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
