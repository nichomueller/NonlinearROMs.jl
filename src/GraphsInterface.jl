"""
    abstract type AbstractGraph{D} end

A directed graph given purely as parallel edge-index arrays (no vertex
mutation, no adjacency lists): everything downstream (`GraphCache`,
`gather_data`/`scatter_data`/`attention` in `InducedMeasures.jl`) only ever
needs the triplet `(src_ids,dst_ids,edge_weights)` plus the vertex/edge
counts, so that is the entire interface. Source and destination vertices range
over the same point set (the points where the kernel integral is computed):
reading the integral on a different space is the job of a projection, not of the
graph. Concrete subtypes implement `num_vertices`, `num_edges`, `get_src_ids`,
`get_dst_ids`, `get_edge_weights`; `has_edge`, `outneighbors`/`inneighbors`,
`out_weights`/`in_weights` are generic on top of those.
"""
abstract type AbstractGraph{D} end

dimension(g::AbstractGraph{D}) where D = D
num_vertices(g::AbstractGraph) = @abstractmethod
num_edges(g::AbstractGraph) = @abstractmethod
get_src_ids(g::AbstractGraph) = @abstractmethod
get_dst_ids(g::AbstractGraph) = @abstractmethod
get_edge_weights(g::AbstractGraph) = @abstractmethod
induced_subgraph(g::AbstractGraph,indices) = @abstractmethod

function has_edge(g::AbstractGraph,s::Integer,d::Integer)
  srcs,dsts = get_src_ids(g),get_dst_ids(g)
  any(k -> srcs[k] == s && dsts[k] == d,eachindex(srcs))
end

"""
    outneighbors(g::AbstractGraph,s::Integer)
    inneighbors(g::AbstractGraph,d::Integer)
    out_weights(g::AbstractGraph,s::Integer)
    in_weights(g::AbstractGraph,d::Integer)

Destinations/sources of every edge touching vertex `s`/`d` (resp. their
weights), in edge-list order. `O(num_edges(g))`: convenience accessors for
inspection/testing, not meant for a hot loop.
"""
outneighbors(g::AbstractGraph,s::Integer) = get_dst_ids(g)[findall(==(s),get_src_ids(g))]
inneighbors(g::AbstractGraph,d::Integer) = get_src_ids(g)[findall(==(d),get_dst_ids(g))]
out_weights(g::AbstractGraph,s::Integer) = get_edge_weights(g)[findall(==(s),get_src_ids(g))]
in_weights(g::AbstractGraph,d::Integer) = get_edge_weights(g)[findall(==(d),get_dst_ids(g))]

"""
    struct WeightedGraph{D,Ti<:Integer,Tv<:Real} <: AbstractGraph{D}
      src_ids::Vector{Ti}
      dst_ids::Vector{Ti}
      weights::Vector{Tv}
      nvertices::Ti
    end

    WeightedGraph{D}(src_ids,dst_ids,weights[,nvertices])

A directed graph as a plain edge list over a single vertex set:
`src_ids[k] -> dst_ids[k]` has weight `weights[k]`. `nvertices` is best passed
explicitly, since a vertex with no incident edge would otherwise be dropped
from the count; when omitted it is inferred as the largest vertex id. Built by
[`build_graph`](@ref).
"""
struct WeightedGraph{D,Ti<:Integer,Tv<:Real} <: AbstractGraph{D}
  src_ids::Vector{Ti}
  dst_ids::Vector{Ti}
  weights::Vector{Tv}
  nvertices::Ti
  function WeightedGraph{D}(
    src_ids::Vector{Ti},
    dst_ids::Vector{Ti},
    weights::Vector{Tv},
    nvertices::Integer
    ) where {D,Ti<:Integer,Tv<:Real}
    @check length(src_ids) == length(dst_ids) == length(weights)
    @check all(i -> 1 <= i <= nvertices,src_ids) && all(i -> 1 <= i <= nvertices,dst_ids)
    new{D,Ti,Tv}(src_ids,dst_ids,weights,Ti(nvertices))
  end
end

function WeightedGraph{D}(src_ids::Vector{Ti},dst_ids::Vector{Ti},weights::Vector) where {D,Ti}
  nvertices = max(maximum(src_ids;init=zero(Ti)),maximum(dst_ids;init=zero(Ti)))
  WeightedGraph{D}(src_ids,dst_ids,weights,nvertices)
end

function WeightedGraph{D}(A::AbstractSparseMatrix{Tv,Ti}) where {D,Ti<:Integer,Tv<:Real}
  @check size(A,1) == size(A,2) "A graph can only be built from a square matrix"
  dst_ids,src_ids,weights = findnz(A)
  WeightedGraph{D}(src_ids,dst_ids,weights,size(A,1))
end

num_vertices(g::WeightedGraph) = g.nvertices
num_edges(g::WeightedGraph) = length(g.src_ids)
get_src_ids(g::WeightedGraph) = g.src_ids
get_dst_ids(g::WeightedGraph) = g.dst_ids
get_edge_weights(g::WeightedGraph) = g.weights

function Base.copy(g::WeightedGraph{D}) where D
  WeightedGraph{D}(copy(g.src_ids),copy(g.dst_ids),copy(g.weights),g.nvertices)
end

"""
    struct NystromSubgraph{A<:AbstractGraph,B<:AbstractVector{<:Integer}} <: AbstractGraph
      graph::A
      vertex_map::B
    end

`graph` is the induced subgraph on a random subset of vertices (a Nyström
landmark subsample), `vertex_map[i]` the original vertex id of its `i`-th
vertex.
"""
struct NystromSubgraph{D,A<:AbstractGraph{D},B<:AbstractVector{<:Integer}} <: AbstractGraph{D}
  graph::A
  vertex_map::B
end

function NystromSubgraph(indices::AbstractVector,g::AbstractGraph)
  g′,vmap = induced_subgraph(g,indices)
  NystromSubgraph(g′,vmap)
end

function NystromSubgraph(rng::AbstractRNG,g::AbstractGraph;subgraph_size=100)
  n = num_vertices(g)
  i = randperm(rng,n)
  indices = i[1:min(subgraph_size,n)]
  NystromSubgraph(indices,g)
end

function NystromSubgraph(g::AbstractGraph;kwargs...)
  NystromSubgraph(Random.default_rng(),g;kwargs...)
end

num_vertices(g::NystromSubgraph) = num_vertices(g.graph)
num_edges(g::NystromSubgraph) = num_edges(g.graph)
get_src_ids(g::NystromSubgraph) = get_src_ids(g.graph)
get_dst_ids(g::NystromSubgraph) = get_dst_ids(g.graph)
get_edge_weights(g::NystromSubgraph) = get_edge_weights(g.graph)

Base.copy(g::NystromSubgraph) = NystromSubgraph(copy(g.graph),copy(g.vertex_map))

"""
    induced_subgraph(g::AbstractGraph,indices::AbstractVector{<:Integer}) -> (subgraph,vertex_map)

The subgraph induced by `indices`: keeps every edge whose two
endpoints are both in `indices`, relabelled onto `1:length(indices)`.
`vertex_map[i]` is the original id of the new vertex `i`.
"""
function induced_subgraph(g::WeightedGraph{D},indices::AbstractVector{<:Integer}) where D
  allunique(indices) || throw(ArgumentError("Vertices in subgraph list must be unique"))

  vertex_map = collect(indices)
  vset = Set(vertex_map)
  newid = Dict(v => i for (i,v) in enumerate(vertex_map))

  srcs,dsts,ws = get_src_ids(g),get_dst_ids(g),get_edge_weights(g)
  I = eltype(srcs)[]
  J = eltype(dsts)[]
  W = eltype(ws)[]
  for k in eachindex(srcs)
    s,d = srcs[k],dsts[k]
    (s in vset && d in vset) || continue
    push!(I,newid[s])
    push!(J,newid[d])
    push!(W,ws[k])
  end

  m = length(vertex_map)
  WeightedGraph{D}(I,J,W,m),vertex_map
end

# utils

"""
    build_graph(coords;radius=1.0,scale=10) -> WeightedGraph

Radius graph on `coords`: an edge `i -> j` for every pair with
`norm(coords[i]-coords[j]) <= radius`, up to a floating-point tolerance,
including self-loops (distance `0` is always within radius), so every vertex
has at least one incoming edge. The weight of an edge is its length divided by
the length of the longest edge, so the weights lie in `[0,1]`.

The tolerance is scaled by the magnitude of the *coordinates*, not of
`radius` itself: the rounding error in `norm(coord-neighbor)` grows with the
operands' magnitude, so comparing against `eps(radius)` alone would be far
too tight whenever the points sit away from the origin, silently dropping
exact boundary-of-the-ball edges.
"""
function build_graph(coords::AbstractVector{<:Point{D,T}};radius=1.0,scale=10) where {D,T}
  r = float(radius)
  cmax = isempty(coords) ? zero(r) : maximum(norm,coords)
  rtol = r + scale*max(eps(r),eps(float(cmax)))

  data = map(x -> SVector(Tuple(x)),coords)
  tree = BallTree(data)

  I = Int[]
  J = Int[]
  W = TData[]
  for (i,coord) in enumerate(coords)
    q = SVector(Tuple(coord))
    for j in inrange(tree,q,rtol)
      push!(I,i)
      push!(J,j)
      push!(W,norm(coord-coords[j]))
    end
  end

  wmax = maximum(W;init=zero(TData))
  wmax > 0 && (W ./= wmax)
  WeightedGraph{D}(I,J,W,length(coords))
end

function build_subgraph(coords::AbstractVector{<:Point};subgraph_size=100,kwargs...)
  coordmat = hcat(map(x -> SVector(Tuple(x)),coords)...)
  k = kmeans(coordmat,subgraph_size)
  g = build_graph(coords;kwargs...)
  NystromSubgraph(k,g)
end

function get_centers(x::AbstractVector{Point{D,T}},n::Int) where {D,T}
  x′ = hcat(map(x -> SVector(Tuple(x)),x)...)
  k = kmeans(x′,n)
  c = zeros(Point{D,T},n)
  for i in 1:n
    c[i] = Point{D,T}(Tuple(k.centers[i]))
  end
  c
end