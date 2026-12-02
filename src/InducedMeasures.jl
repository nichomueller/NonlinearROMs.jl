# message passing

abstract type MPRule end

MPRule() = PlainMP()

combine_message(::MPRule,src,dst,args...) = @abstractmethod

function combine_message(r::MPRule,src,dst;edge_weights=nothing)
  isnothing(edge_weights) && return combine_message(r,src,dst)
  k = size(src,2)
  w0 = reshape(edge_weights,1,1,:)
  w = k == 1 ? w0 : repeat(w0;inner=(1,k,1))
  combine_message(r,src,dst,w)
end

struct PlainMP <: MPRule end

combine_message(::PlainMP,src,dst,args...) = vcat(src,dst,args...)

struct AnchoredMP <: MPRule end

combine_message(::AnchoredMP,src,dst,args...) = vcat(dst,src .- dst,args...)

struct DifferenceMP <: MPRule end

combine_message(::DifferenceMP,src,dst;kwargs...) = src .- dst
combine_message(::DifferenceMP,src,dst,args...) = src .- dst

struct CompositeMP <: MPRule end

function combine_message(::CompositeMP,src,dst,args...)
  combine_message(DifferenceMP(),src,dst)
end

function combine_message(::CompositeMP,src,dst,w)
  combine_message(PlainMP(),combine_message(DifferenceMP(),src,dst),w)
end

function compute_weights(proj::NeuralProjection)
  @notimplemented
end

function compute_weights(proj::LinearProjection)
  compute_weights(proj.space)
end

function compute_weights(space::FESpace)
  M = RBSteady._assemble_operator(L2(),space,space)
  TData.(M)
end

struct GraphCache{A<:AbstractGraph,B<:AbstractVector,C<:AbstractVector}
  graph::A
  src_ids::B
  dst_ids::B
  weights::C
end

function GraphCache(graph::AbstractGraph)
  GraphCache(graph,get_src_ids(graph),get_dst_ids(graph),get_edge_weights(graph))
end

num_vertices(cache::GraphCache) = num_vertices(cache.graph)
num_edges(cache::GraphCache) = num_edges(cache.graph)
get_src_ids(cache::GraphCache) = cache.src_ids
get_dst_ids(cache::GraphCache) = cache.dst_ids
get_edge_weights(cache::GraphCache) = cache.weights

function compute_weights(cache::GraphCache)
  deg = zeros(Int,num_vertices(cache))
  for d in get_dst_ids(cache)
    deg[d] += 1
  end
  @check minimum(deg) >= 1 "Every vertex must have at least one incoming edge (e.g. a self-loop) for the mean-aggregation (1/degree) weighting to be well defined"
  inv_deg = zeros(TData,num_vertices(cache))
  for (i,di) in enumerate(deg)
    iszero(di) && continue
    inv_deg[i] = TData(inv(di))
  end
  return reshape(inv_deg,1,num_vertices(cache),1)
end

"""
    struct InducedMeasure{A<:MPRule,B,C}
      rule::A
      weights::B
      metadata::C
      coord_dims::Int
    end

`coord_dims` is the dimension of the point cloud the measure was built on
(e.g. `2` for a 2D mesh/point cloud) — the measure itself (a mass matrix or
a radius graph) carries no coordinate information once built, so this has
to be threaded through at construction time (see [`_coord_dims`](@ref)).
"""
struct InducedMeasure{A<:MPRule,B,C}
  rule::A
  weights::B
  metadata::C
  coord_dims::Int
end

function InducedMeasure(rule::MPRule,weights::AbstractArray;coord_dims::Int=0)
  InducedMeasure(rule,weights,nothing,coord_dims)
end

function InducedMeasure(rule::MPRule,graph::AbstractGraph;coord_dims::Int=0)
  metadata = GraphCache(graph)
  weights = compute_weights(metadata)
  InducedMeasure(rule,weights,metadata,coord_dims)
end

function InducedMeasure(rule::MPRule,space::FESpace;coord_dims::Int=num_point_dims(get_triangulation(space)))
  weights = compute_weights(space)
  InducedMeasure(rule,weights;coord_dims)
end

function InducedMeasure(rule::MPRule,args...;coord_dims::Int=0)
  weights = compute_weights(args...)
  InducedMeasure(rule,weights;coord_dims)
end

function InducedMeasure(args...;message_rule::MPRule=MPRule(),kwargs...)
  InducedMeasure(message_rule,args...;kwargs...)
end

get_weights(meas::InducedMeasure) = meas.weights
get_message_rule(meas::InducedMeasure) = meas.rule
get_coord_dims(meas::InducedMeasure) = meas.coord_dims

# Precomputed/traced measure state (e.g. gather/scatter index arrays transferred
# once to XDEV) is not wired up for the current IntegralMeasure/GraphMeasure yet;
# `IntegralKernels.jl`'s `IntegralKernel` always takes the plain
# `gather_data`/`integration` path below until that lands.
measure_state(::InducedMeasure) = nothing

function integration(a::AbstractData,meas::InducedMeasure)
  msg = "Integrand must be of size (latent_dim, num_edges, num_samples), where num_edges == $(num_edges(meas)); got size $(size(a))"
  @check size(a,2) == num_edges(meas) msg
  _integration(a,meas)
end

function _integration(a::AbstractData,meas::InducedMeasure)
  @notimplemented
end

const IntegralMeasure{A<:MPRule} = InducedMeasure{A,<:AbstractSparseMatrix,Nothing}

num_vertices(meas::IntegralMeasure) = size(get_weights(meas),1)
num_edges(meas::IntegralMeasure) = nnz(get_weights(meas))
get_src_ids(meas::IntegralMeasure) = findnz(get_weights(meas))[2]
get_dst_ids(meas::IntegralMeasure) = findnz(get_weights(meas))[1]
get_edge_weights(meas::IntegralMeasure) = nonzeros(get_weights(meas))

function _integration(a::AbstractData,meas::IntegralMeasure)
  w = get_edge_weights(meas)
  scatter_data(a.*reshape(w,1,:,1),meas)
end

const GraphMeasure{A<:MPRule} = InducedMeasure{A,<:AbstractArray,<:GraphCache}

num_vertices(meas::GraphMeasure) = num_vertices(meas.metadata)
num_edges(meas::GraphMeasure) = num_edges(meas.metadata)
get_src_ids(meas::GraphMeasure) = get_src_ids(meas.metadata)
get_dst_ids(meas::GraphMeasure) = get_dst_ids(meas.metadata)
get_edge_weights(meas::GraphMeasure) = get_edge_weights(meas.metadata)

function _integration(a::AbstractData,meas::GraphMeasure)
  w = get_weights(meas)
  scatter_data(a,meas) .* w
end

"""
    gather_data(vals,g::AbstractGraph) -> per-edge array

Pure indexing (`src.(edges(g))`/`dst.(edges(g))` are computed from `g` alone, never
from `vals`, so they're ordinary concrete arrays even when `vals` is a Reactant-traced
tensor): no edge ever needs to accumulate more than one value, unlike `scatter_data`,
so a plain vectorised gather suffices and no per-edge Julia loop is traced. A loop
here would otherwise get unrolled into one set of MLIR ops per edge -- fine at
boh.jl's ~200 edges, but a multi-field graph (e.g. Stokes' combined velocity+pressure
point cloud) can have tens of thousands, enough to exhaust Reactant's internal
MLIR symbol-naming budget.

Each edge's output column is the source node's features stacked on top of the
destination node's (channel axis doubles, `2*size(vals,1)`), not a separate output
column per endpoint (`gather`, unlike `scatter`, never accumulates, so there's
no `op`/`dstsize` to combine src/dst into one pass -- two separate gathers are needed,
one per endpoint, then `vcat`'d along the channel axis).
"""
function gather_data(vals::AbstractData,meas::InducedMeasure)
  @check size(vals,2) == num_vertices(meas) "The final dimension must match the number of graph vertices"

  ids_src = get_src_ids(meas)
  ids_dst = get_dst_ids(meas)
  edge_weights = get_edge_weights(meas)
  rule = get_message_rule(meas)

  v′ = permutedims(vals,(1,3,2))
  src′ = gather(v′,ids_src)
  dst′ = gather(v′,ids_dst)
  out′ = combine_message(rule,src′,dst′;edge_weights)
  permutedims(out′,(1,3,2))
end

"""
    scatter_data(vals,g::AbstractGraph) -> per-vertex array

Sums `vals` (one column per edge, in `edges(g)` order; leading axes = channels) into
its destination vertex: `out[...,dst(e_k)] += vals[...,k]`. The shared building block
behind both the uniform-mean aggregation used by `_integration(a,::AbstractGraph)`
(plain GNO) and the softmax-weighted aggregation in `attention`/`AttentionKernel`
(HAMLET): the only difference between the two is what's summed -- `vals` itself for a
fixed `1/degree` weight, or `α .* vals` for a learned, data-dependent one.

Unlike `gather_data`, this genuinely needs to accumulate (several edges can share a
destination vertex), so a plain vectorised `getindex`-style gather doesn't suffice --
`scatter(+,...)` is used instead (the same primitive `GNNGraphs.jl` builds its
own message passing on), rather than either a per-edge loop (gets unrolled into one
set of MLIR ops per edge under a Reactant/Enzyme trace -- fine at boh.jl's ~200 edges,
but a multi-field graph, e.g. Stokes' combined velocity+pressure point cloud, can have
tens of thousands, enough to exhaust Reactant's internal MLIR symbol-naming budget) or
the previous dense `(nv,ne)` incidence-matrix matmul (whose own construction was a
`setindex!`-based loop with the same problem, needing a separate precomputed-and-cached
path to stay off the traced call stack entirely). `scatter`'s own edge axis is
the array's *last* dimension, not `vals`'s second (see `AbstractData`'s
`(D,N,K)` layout), hence the `permutedims` wrapping either side of the call.
"""
function scatter_data(vals::AbstractData,meas::InducedMeasure)
  @check size(vals,2) == num_edges(meas) "The number of columns in `vals` must match the number of graph edges"
  ids_dst = get_dst_ids(meas)
  d,_,k = size(vals)
  v′ = permutedims(vals,(1,3,2))
  out′ = scatter(+,v′,ids_dst;dstsize=(d,k,num_vertices(meas)))
  permutedims(out′,(1,3,2))
end

"""
    attention(scores::AbstractVector,g::AbstractGraph) -> per-edge weights

Normalizes `scores` (one per edge) into attention weights: a numerically-stable
softmax over the scores of every edge sharing the same destination vertex (a
per-vertex group, not a single global softmax over all edges).

Same `scatter` approach as `scatter_data`, applied to the two group
reductions a segmented softmax needs (max-per-group, then sum-per-group of the
shifted exponentials) instead of three sequential per-edge scalar loops, for the
same Reactant/MLIR-scaling reason. `scores`/`dsts` are already 1-D (one entry per
edge, no channel/sample axes), so no `permutedims` wrapping is needed here, unlike
`gather_data`/`scatter_data`.
"""
function attention(scores::AbstractVector{T},meas::InducedMeasure) where T
  @check length(scores) == num_edges(meas) "The number of scores must match the number of graph edges"
  ids_dst = get_dst_ids(meas)
  maxs = scatter(max,scores,ids_dst;dstsize=(num_vertices(meas),),init=typemin(T))
  α = exp.(scores .- maxs[ids_dst])
  sums = scatter(+,α,ids_dst;dstsize=(num_vertices(meas),))
  α ./= sums[ids_dst]
  return α
end