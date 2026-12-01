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
  proj
end

function compute_weights(space::FESpace,points::EvaluationPoints=EvaluationPoints(space))
  proj = L2Projection(space,points)
  compute_weights(proj)
end

function compute_weights(graph::AbstractGraph)
  deg = zeros(Int,nv(graph))
  for d in get_dst_ids(f)
    deg[d] += 1
  end
  @check maximum(deg) == nv(graph)
  inv_deg = zeros(TData,nv(graph))
  for (i,di) in enumerate(deg)
    iszero(di) && continue
    inv_deg[i] = TData(inv(di))
  end
  return reshape(inv_deg,1,nv(graph),1)
end

function compute_weights(graph::AbstractGraph)
  w = get_edge_weights(graph)
  wmax = maximum(w)
  wmax > 0 && (w ./= wmax)
  TData.(w)
end

struct GraphCache{A<:AbstractGraph,B<:AbstractVector,C<:AbstractVector}
  graph::A
  src_ids::B
  dst_ids::B
  weights::C
end

function GraphCache(graph::AbstractGraph)
  e = edges(graph)
  src_ids,dst_ids = map(e) do e
    (src(e),dst(e))
  end |> tuple_of_arrays
  w = get_edge_weights(graph)
  GraphCache(graph,src_ids,dst_ids,w)
end

function GraphCache(graph::BipartiteGraph)
  src_edges = edges(graph.in_graph)
  dst_edges = edges(graph.out_graph)
  @check length(src_edges) == length(dst_edges)
  src_ids,dst_ids = map(zip(src_edges,dst_edges)) do srce,dste
    (src(srce),dst(dste))
  end |> tuple_of_arrays
  w = get_edge_weights(graph)
  GraphCache(graph,src_ids,dst_ids,w)
end

num_vertices(cache::GraphCache) = nv(cache.graph)
num_edges(cache::GraphCache) = ne(cache.graph)
get_src_ids(cache::GraphCache) = cache.src_ids
get_dst_ids(cache::GraphCache) = cache.dst_ids
get_edge_weights(cache::GraphCache) = cache.weights

struct InducedMeasure{A<:MPRule,B,C}
  rule::A
  weights::B
  metadata::C
end

function InducedMeasure(rule::MPRule,weights)
  InducedMeasure(rule,weights,nothing)
end

function InducedMeasure(space::DiscreteSpace;message_rule::MPRule=MPRule())
  weights = compute_weights(space)
  InducedMeasure(space,weights,message_rule)
end

function InducedMeasure(rule::MPRule,graph::AbstractGraph)
  weights = compute_weights(graph)
  metadata = GraphCache(graph)
  InducedMeasure(rule,weights,metadata)
end

function InducedMeasure(rule::MPRule,args...)
  weights = compute_weights(args...)
  InducedMeasure(rule,weights)
end

function InducedMeasure(args...;message_rule::MPRule=MPRule())
  InducedMeasure(message_rule,args...)
end

get_weights(meas::InducedMeasure) = meas.weights
get_message_rule(meas::InducedMeasure) = meas.rule

function integration(a::AbstractData,meas::InducedMeasure)
  msg = "Integrand must be of size (latent_dim, num_edges, num_samples), where num_edges == $(num_edges(meas)); got size $(size(a))"
  @check size(a,2) == num_edges(meas) msg
  _integration(a,meas)
end

function _integration(a::AbstractData,meas::InducedMeasure)
  @notimplemented
end

const IntegralMeasure{A<:MPRule} = InducedMeasure{A,<:NeuralProjection,Nothing}

num_vertices(meas::IntegralMeasure) = size(get_weights(meas),1)
num_edges(meas::IntegralMeasure) = nnz(get_weights(meas))
get_src_ids(meas::IntegralMeasure) = findnz(get_weights(meas))[2]
get_dst_ids(meas::IntegralMeasure) = findnz(get_weights(meas))[1]
get_edge_weights(meas::IntegralMeasure) = nonzeros(get_weights(meas))

function _integration(a::AbstractData,meas::IntegralMeasure)
  w = get_edge_weights(meas)
  scatter_data(a.*reshape(w,1,:,1),meas)
end

const GraphMeasure{A<:MPRule} = InducedMeasure{A,<:AbstractVector,<:GraphCache}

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
column per endpoint (`NNlib.gather`, unlike `scatter`, never accumulates, so there's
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
  src′ = NNlib.gather(v′,ids_src)
  dst′ = NNlib.gather(v′,ids_dst)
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
`NNlib.scatter(+,...)` is used instead (the same primitive `GNNGraphs.jl` builds its
own message passing on), rather than either a per-edge loop (gets unrolled into one
set of MLIR ops per edge under a Reactant/Enzyme trace -- fine at boh.jl's ~200 edges,
but a multi-field graph, e.g. Stokes' combined velocity+pressure point cloud, can have
tens of thousands, enough to exhaust Reactant's internal MLIR symbol-naming budget) or
the previous dense `(nv,ne)` incidence-matrix matmul (whose own construction was a
`setindex!`-based loop with the same problem, needing a separate precomputed-and-cached
path to stay off the traced call stack entirely). `NNlib.scatter`'s own edge axis is
the array's *last* dimension, not `vals`'s second (see `AbstractData`'s
`(D,N,K)` layout), hence the `permutedims` wrapping either side of the call.
"""
function scatter_data(vals::AbstractData,meas::InducedMeasure)
  @check size(vals,2) == num_edges(meas) "The number of columns in `vals` must match the number of graph edges"
  ids_dst = get_dst_ids(meas)
  d,_,k = size(vals)
  v′ = permutedims(vals,(1,3,2))
  out′ = NNlib.scatter(+,v′,ids_dst;dstsize=(d,k,num_vertices(meas)))
  permutedims(out′,(1,3,2))
end

"""
    attention(scores::AbstractVector,g::AbstractGraph) -> per-edge weights

Normalizes `scores` (one per edge) into attention weights: a numerically-stable
softmax over the scores of every edge sharing the same destination vertex (a
per-vertex group, not a single global softmax over all edges).

Same `NNlib.scatter` approach as `scatter_data`, applied to the two group
reductions a segmented softmax needs (max-per-group, then sum-per-group of the
shifted exponentials) instead of three sequential per-edge scalar loops, for the
same Reactant/MLIR-scaling reason. `scores`/`dsts` are already 1-D (one entry per
edge, no channel/sample axes), so no `permutedims` wrapping is needed here, unlike
`gather_data`/`scatter_data`.
"""
function attention(scores::AbstractVector{T},meas::InducedMeasure) where T
  @check length(scores) == num_edges(meas) "The number of scores must match the number of graph edges"
  ids_dst = get_dst_ids(meas)
  maxs = NNlib.scatter(max,scores,ids_dst;dstsize=(num_vertices(meas),),init=typemin(T))
  α = exp.(scores .- maxs[ids_dst])
  sums = NNlib.scatter(+,α,ids_dst;dstsize=(num_vertices(meas),))
  α ./= sums[ids_dst]
  return α
end