"""
    abstract type AbstractGraph{D} end

A directed graph given purely as parallel edge-index arrays (no vertex
mutation, no adjacency lists): everything downstream (`GraphCache`,
`gather_data`/`scatter_data`/`attention` in `InducedMeasures.jl`) only ever
needs the triplet `(src_ids,dst_ids,edge_weights)` plus the vertex/edge
counts, so that is the entire interface. Concrete subtypes implement
`num_src_vertices`, `num_dst_vertices`, `num_edges`, `get_src_ids`,
`get_dst_ids`, `get_edge_weights`; `num_vertices`, `has_edge`,
`outneighbors`/`inneighbors`, `out_weights`/`in_weights` are generic on top
of those.
"""
abstract type AbstractGraph{D} end

dimension(g::AbstractGraph{D}) where D = D
num_src_vertices(g::AbstractGraph) = @abstractmethod
num_dst_vertices(g::AbstractGraph) = @abstractmethod
num_edges(g::AbstractGraph) = @abstractmethod
get_src_ids(g::AbstractGraph) = @abstractmethod
get_dst_ids(g::AbstractGraph) = @abstractmethod
get_edge_weights(g::AbstractGraph) = @abstractmethod
induced_subgraph(g::AbstractGraph,indices) = @abstractmethod

"""
    num_vertices(g::AbstractGraph)

Only meaningful for a self graph (`src` and `dst` over the same point set,
the default of [`build_graph`](@ref)): errors otherwise, since a genuinely
bipartite graph has no single vertex count (use `num_src_vertices`/
`num_dst_vertices` instead).
"""
function num_vertices(g::AbstractGraph)
  ns,nd = num_src_vertices(g),num_dst_vertices(g)
  msg = """
  num_vertices is only defined for a self graph (got $ns src vertices, $nd dst vertices);
  use num_src_vertices/num_dst_vertices for a bipartite graph
  """
  @check ns == nd msg
  ns
end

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
      n_src::Ti
      n_dst::Ti
    end

A directed graph as a plain edge list: `src_ids[k] -> dst_ids[k]` has weight
`weights[k]`. `n_src`/`n_dst` (the sizes of the source/destination point
sets) are kept explicitly rather than inferred from
`maximum(src_ids)`/`maximum(dst_ids)`, since a point with no incident edge
would otherwise be silently dropped from the vertex count. Built by
[`build_graph`](@ref).
"""
struct WeightedGraph{D,Ti<:Integer,Tv<:Real} <: AbstractGraph{D}
  src_ids::Vector{Ti}
  dst_ids::Vector{Ti}
  weights::Vector{Tv}
  n_src::Ti
  n_dst::Ti
  function WeightedGraph{D}(
    src_ids::Vector{Ti},
    dst_ids::Vector{Ti},
    weights::Vector{Tv},
    n_src::Ti,
    n_dst::Ti
    ) where {D,Ti<:Integer,Tv<:Real}
    new{D,Ti,Tv}(src_ids,dst_ids,weights,n_src,n_dst)
  end
end

num_src_vertices(g::WeightedGraph) = g.n_src
num_dst_vertices(g::WeightedGraph) = g.n_dst
num_edges(g::WeightedGraph) = length(g.src_ids)
get_src_ids(g::WeightedGraph) = g.src_ids
get_dst_ids(g::WeightedGraph) = g.dst_ids
get_edge_weights(g::WeightedGraph) = g.weights

function Base.copy(g::WeightedGraph{D}) where D
  WeightedGraph{D}(copy(g.src_ids),copy(g.dst_ids),copy(g.weights),g.n_src,g.n_dst)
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

function NystromSubgraph(rng::AbstractRNG,g::AbstractGraph;subgraph_size=100)
  n = num_vertices(g)
  i = randperm(rng,n)
  indices = i[1:min(subgraph_size,n)]
  g′,vmap = induced_subgraph(g,indices)
  NystromSubgraph(g′,vmap)
end

function NystromSubgraph(g::AbstractGraph;kwargs...)
  NystromSubgraph(Random.default_rng(),g;kwargs...)
end

num_src_vertices(g::NystromSubgraph) = num_src_vertices(g.graph)
num_dst_vertices(g::NystromSubgraph) = num_dst_vertices(g.graph)
num_edges(g::NystromSubgraph) = num_edges(g.graph)
get_src_ids(g::NystromSubgraph) = get_src_ids(g.graph)
get_dst_ids(g::NystromSubgraph) = get_dst_ids(g.graph)
get_edge_weights(g::NystromSubgraph) = get_edge_weights(g.graph)

Base.copy(g::NystromSubgraph) = NystromSubgraph(copy(g.graph),copy(g.vertex_map))

"""
    induced_subgraph(g::AbstractGraph,indices::AbstractVector{<:Integer}) -> (subgraph,vertex_map)

The subgraph induced by `indices` (a self graph only, i.e.
`num_src_vertices(g) == num_dst_vertices(g)`): keeps every edge whose two
endpoints are both in `indices`, relabelled onto `1:length(indices)`.
`vertex_map[i]` is the original id of the new vertex `i`.
"""
function induced_subgraph(g::WeightedGraph{D},indices::AbstractVector{<:Integer}) where D
  allunique(indices) || throw(ArgumentError("Vertices in subgraph list must be unique"))
  num_vertices(g) # self-graph check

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
  WeightedGraph{D}(I,J,W,m,m),vertex_map
end

# utils

"""
    build_graph(in_coords,out_coords=in_coords;radius=1.0,scale=10) -> WeightedGraph

Radius graph: an edge `i -> j` for every pair with
`norm(in_coords[i]-out_coords[j]) <= radius`, up to a floating-point
tolerance. `out_coords===in_coords` (the default) gives the usual self
graph, including self-loops (distance `0` is always within radius); passing
a different `out_coords` gives a genuine bipartite (src -> dst) graph, with
`in_coords`/`out_coords` allowed to differ in length.

The tolerance is scaled by the magnitude of the *coordinates*, not of
`radius` itself: the rounding error in `norm(coord-neighbor)` grows with the
operands' magnitude, so comparing against `eps(radius)` alone would be far
too tight whenever the points sit away from the origin, silently dropping
exact boundary-of-the-ball edges.
"""
function build_graph(
  in_coords::AbstractVector{<:Point{D,T}},
  out_coords::AbstractVector{<:Point{D,T}}=in_coords;
  radius=1.0,scale=10
  ) where {D,T}

  r = float(radius)
  cmax_in = isempty(in_coords) ? zero(r) : maximum(norm,in_coords)
  cmax_out = isempty(out_coords) ? zero(r) : maximum(norm,out_coords)
  rtol = r + scale*max(eps(r),eps(float(max(cmax_in,cmax_out))))

  out_data = map(x -> SVector(Tuple(x)),out_coords)
  out_tree = BallTree(out_data)

  I = Int[]
  J = Int[]
  W = TData[]
  for (i,coord) in enumerate(in_coords)
    q = SVector(Tuple(coord))
    for j in inrange(out_tree,q,rtol)
      push!(I,i)
      push!(J,j)
      push!(W,norm(coord-out_coords[j]))
    end
  end

  WeightedGraph{D}(I,J,W,length(in_coords),length(out_coords))
end