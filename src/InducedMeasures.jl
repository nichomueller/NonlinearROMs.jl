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

function compute_weights(g::AbstractGraph)
  deg = zeros(Int,num_vertices(g))
  for d in get_dst_ids(g)
    deg[d] += 1
  end
  @check minimum(deg) >= 1 "Every vertex must have at least one incoming edge (e.g. a self-loop) for the mean-aggregation (1/degree) weighting to be well defined"
  inv_deg = zeros(TData,num_vertices(g))
  for (i,di) in enumerate(deg)
    iszero(di) && continue
    inv_deg[i] = TData(inv(di))
  end
  return reshape(inv_deg,1,num_vertices(g),1)
end

abstract type InducedMeasure end

get_message_rule(meas::InducedMeasure) = @abstractmethod
get_graph(meas::InducedMeasure) = @abstractmethod
get_weights(meas::InducedMeasure) = @abstractmethod

dimension(meas::InducedMeasure) = dimension(get_graph(meas))
num_vertices(meas::InducedMeasure) = num_vertices(get_graph(meas))
num_edges(meas::InducedMeasure) = num_edges(get_graph(meas))
get_src_ids(meas::InducedMeasure) = get_src_ids(get_graph(meas))
get_dst_ids(meas::InducedMeasure) = get_dst_ids(get_graph(meas))
get_edge_weights(meas::InducedMeasure) = get_edge_weights(get_graph(meas))

integration(a::AbstractData,meas::InducedMeasure) = @abstractmethod

"""
    struct GraphMeasure{A<:MPRule,B<:AbstractGraph,C} <: InducedMeasure
      rule::A
      graph::B
      weights::C
    end
"""
struct GraphMeasure{A<:MPRule,B<:AbstractGraph,C} <: InducedMeasure
  rule::A
  graph::B
  weights::C
end

function InducedMeasure(rule::MPRule,graph::AbstractGraph)
  weights = compute_weights(graph)
  GraphMeasure(rule,graph,weights)
end

function InducedMeasure(rule::MPRule,args...;kwargs...)
  graph = build_graph(args...;kwargs...)
  InducedMeasure(rule,graph)
end

function InducedMeasure(args...;message_rule::MPRule=MPRule(),kwargs...)
  InducedMeasure(message_rule,args...;kwargs...)
end

"""
    NystromMeasure(points;num_landmarks,radius,sampling=FarthestPointSampling(),
      message_rule=MPRule(),kwargs...) -> GraphMeasure

Graph measure of a Nyström graph (see [`build_nystrom_graph`](@ref)): the kernel
integral at every point is the mean over the landmarks within `radius`.
"""
function NystromMeasure(rule::MPRule,args...;kwargs...)
  graph = build_nystrom_graph(args...;kwargs...)
  InducedMeasure(rule,graph)
end

function NystromMeasure(args...;message_rule::MPRule=MPRule(),kwargs...)
  NystromMeasure(message_rule,args...;kwargs...)
end

get_message_rule(meas::GraphMeasure) = meas.rule
get_graph(meas::GraphMeasure) = meas.graph
get_weights(meas::GraphMeasure) = meas.weights

function integration(a::AbstractData,meas::GraphMeasure)
  msg = "Integrand must be of size (latent_dim, num_edges, num_samples), where num_edges == $(num_edges(meas)); got size $(size(a))"
  @check size(a,2) == num_edges(meas) msg
  w = get_weights(meas)
  scatter_data(a,meas) .* w
end

"""
    struct ProjectionMeasure{A<:NeuralProjection,B<:AbstractMatrix,C<:InducedMeasure} <: InducedMeasure
      projection::A
      evaluation::B
      measure::C
    end

Discretisation of the kernel integral `(K v)(x) = ∫ κ(x,y,...) v(y) dy` on a (scalar)
FE space `V` (the integration space). Built by `InducedMeasure(Projection(V,points))`:
the data of a kernel layer lives at the evaluation points; the integral is computed on
the DoFs of `V`:

1. the inputs of `κ` and the hidden state `v` are projected onto `V`, one latent
   channel at a time (`projection`, the traceable, single precision version of the
   projection onto `V`: points → DoFs);
2. the integral is assembled with the row-normalised mass matrix `D⁻¹M` of `V`, where
   `M_ij = ∫ φ_i φ_j` and `D = diag(Σ_j M_ij)`, i.e.
   `(K v)_i = Σ_j (M_ij/D_ii) κ(y_i,y_j,...) v_j`: `measure` is the graph of the nonzeros
   of `M` (edge `j → i` with weight `M_ij/D_ii`), the messages are multiplied by the edge
   weights and summed, and the weights are not fed to `κ`;
3. the result, defined on the DoFs, is evaluated back at the evaluation points
   (`evaluation`: DoFs → points).

With `κ ≡ 1`, step 2 is `D⁻¹M v`, a weighted average of `v` over the support of `φ_i`
that reproduces constants: `M` only couples DoFs whose basis functions overlap, so the
integral is local, not over `Ω`. The row sums must be positive (they are not, e.g., for
P2 simplices).
"""
struct ProjectionMeasure{A<:NeuralProjection,B<:AbstractMatrix,C<:InducedMeasure} <: InducedMeasure
  projection::A
  evaluation::B
  measure::C
end

function InducedMeasure(projection::NoProjection,args...;kwargs...)
  InducedMeasure(args...;kwargs...)
end

function InducedMeasure(projection::LinearProjection,args...;message_rule=MPRule(),kwargs...)
  P = get_projection(projection)
  msg = """
  The integration space must be scalar-valued: each latent channel of the kernel
  layer is projected onto it and integrated as a scalar field
  """
  @check size(P,2) == num_points(projection.points) msg
  D = dimension(projection.points)
  M = build_operator(projection.space;style=L2())
  d = vec(sum(M;dims=2)) # rows are the destinations
  @check all(d .> 0) "Row-sum lumping needs positive row sums"
  graph = WeightedGraph{D}(TData.(Diagonal(inv.(d))*M))
  measure = InducedMeasure(message_rule,graph;kwargs...)
  evaluation = build_evaluation(projection.space,projection.points)
  ProjectionMeasure(traceable(projection),TData.(evaluation),measure)
end

get_message_rule(meas::ProjectionMeasure) = get_message_rule(meas.measure)
get_graph(meas::ProjectionMeasure) = get_graph(meas.measure)
get_weights(meas::ProjectionMeasure) = get_weights(meas.measure)

function integration(a::AbstractData,meas::ProjectionMeasure)
  msg = "Integrand must be of size (latent_dim, num_edges, num_samples), where num_edges == $(num_edges(meas)); got size $(size(a))"
  @check size(a,2) == num_edges(meas) msg
  w = reshape(TData.(get_edge_weights(meas)),1,:,1)
  _to_points(meas,scatter_data(a .* w,meas.measure))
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

function gather_data(a::AbstractData,meas::ProjectionMeasure)
  gather_data(_to_dofs(meas,a),meas.measure)
end

"""
    scatter_data(vals,g::AbstractGraph) -> per-vertex array

Sums `vals` (one column per edge, in `edges(g)` order; leading axes = channels) into
its destination vertex: `out[...,dst(e_k)] += vals[...,k]`. The shared building block
behind both the uniform-mean aggregation used by `integration(a,::AbstractGraph)`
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

# utils

_to_dofs(meas::ProjectionMeasure,v::AbstractData) = _channel_mul(get_projection(meas.projection),v)
_to_points(meas::ProjectionMeasure,v::AbstractData) = _channel_mul(meas.evaluation,v)

function _channel_mul(A::AbstractMatrix,v::AbstractData)
  D,N,K = size(v)
  @check size(A,2) == N
  vmat = reshape(permutedims(v,(2,1,3)),N,D*K)
  x = A*vmat
  permutedims(reshape(x,size(A,1),D,K),(2,1,3))
end