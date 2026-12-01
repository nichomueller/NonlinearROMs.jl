"""
    WeightedSimpleDiGraph{Ti<:Integer,Tv<:Real} <: AbstractSimpleGraph{Ti}

A directed graph with the same internal layout as `Graphs.SimpleDiGraph{Ti}`
(a pair of sorted forward/backward adjacency lists), extended with a scalar
weight attached to every directed edge from both endpoints' perspectives:

- `fweights[s][k]` is the weight of the edge `s -> fadjlist[s][k]`, stored
  alongside `fadjlist` for O(1) access when iterating `outneighbors(g,s)`.
- `bweights[d][k]` is the weight of the edge `badjlist[d][k] -> d`, stored
  alongside `badjlist` for O(1) access when iterating `inneighbors(g,d)`.

By default `add_edge!` stores the same value on both sides of an edge; pass
distinct forward/backward weights explicitly for asymmetric couplings (e.g.
upwinded or non-symmetric operators on a mesh).
"""
mutable struct WeightedSimpleDiGraph{Ti<:Integer,Tv<:Real} <: AbstractSimpleGraph{Ti}
  ne::Int
  fadjlist::Vector{Vector{Ti}}
  badjlist::Vector{Vector{Ti}}
  fweights::Vector{Vector{Tv}}
  bweights::Vector{Vector{Tv}}

  function WeightedSimpleDiGraph{Ti,Tv}(
    ne::Int,
    fadjlist::Vector{Vector{Ti}},
    badjlist::Vector{Vector{Ti}},
    fweights::Vector{Vector{Tv}},
    bweights::Vector{Vector{Tv}}
    ) where {Ti<:Integer,Tv<:Real}

    SimpleGraphs.throw_if_invalid_eltype(Ti)
    return new{Ti,Tv}(ne,fadjlist,badjlist,fweights,bweights)
  end
end

function WeightedSimpleDiGraph(
  ne::Int,
  fadjlist::Vector{Vector{Ti}},
  badjlist::Vector{Vector{Ti}},
  fweights::Vector{Vector{Tv}},
  bweights::Vector{Vector{Tv}}
  ) where {Ti<:Integer,Tv<:Real}

  return WeightedSimpleDiGraph{Ti,Tv}(ne,fadjlist,badjlist,fweights,bweights)
end

function WeightedSimpleDiGraph{Ti,Tv}(n::Integer=0) where {Ti<:Integer,Tv<:Real}
  fadjlist = [Vector{Ti}() for _ in 1:n]
  badjlist = [Vector{Ti}() for _ in 1:n]
  fweights = [Vector{Tv}() for _ in 1:n]
  bweights = [Vector{Tv}() for _ in 1:n]
  return WeightedSimpleDiGraph{Ti,Tv}(0,fadjlist,badjlist,fweights,bweights)
end

WeightedSimpleDiGraph(n::Ti) where {Ti<:Integer} = WeightedSimpleDiGraph{Ti,Float64}(n)
WeightedSimpleDiGraph() = WeightedSimpleDiGraph{Int,Float64}()

function WeightedSimpleDiGraph(g::SimpleDiGraph{Ti},fw::Tv=1.0,bw::Tv=fw) where {Ti<:Integer,Tv<:Real}
  mg = WeightedSimpleDiGraph{Ti,Tv}(nv(g))
  for e in edges(g)
    add_edge!(mg,src(e),dst(e),fw,bw)
  end
  return mg
end

# core AbstractSimpleGraph interface

Graphs.edgetype(::WeightedSimpleDiGraph{Ti}) where Ti = Edge{Ti}
Graphs.is_directed(::Type{<:WeightedSimpleDiGraph}) = true

SimpleGraphs.badj(g::WeightedSimpleDiGraph) = g.badjlist
SimpleGraphs.badj(g::WeightedSimpleDiGraph,v::Integer) = g.badjlist[v]

function Base.copy(g::WeightedSimpleDiGraph{Ti,Tv}) where {Ti,Tv}
  WeightedSimpleDiGraph{Ti,Tv}(
    g.ne,
    Graphs.deepcopy_adjlist(g.fadjlist),
    Graphs.deepcopy_adjlist(g.badjlist),
    Graphs.deepcopy_adjlist(g.fweights),
    Graphs.deepcopy_adjlist(g.bweights)
  )
end

function Base.:(==)(g::WeightedSimpleDiGraph,h::WeightedSimpleDiGraph)
  (
    vertices(g) == vertices(h) &&
    ne(g) == ne(h) &&
    g.fadjlist == h.fadjlist &&
    g.badjlist == h.badjlist &&
    g.fweights == h.fweights &&
    g.bweights == h.bweights
  )
end

function Graphs.has_edge(g::WeightedSimpleDiGraph{Ti},e::Edge{Ti}) where Ti
  s,d = Ti.(Tuple(e))
  verts = vertices(g)
  (s in verts && d in verts) || return false
  @inbounds list = g.fadjlist[s]
  @inbounds list_backedge = g.badjlist[d]
  if length(list) > length(list_backedge)
    d = s
    list = list_backedge
  end
  return Graphs.insorted(d,list)
end

# weighted edge insertion/removal

function Graphs.add_edge!(g::WeightedSimpleDiGraph{Ti,Tv},e::Edge{Ti},fw::Real,bw::Real=fw) where {Ti,Tv}
  s,d = Ti.(Tuple(e))
  verts = vertices(g)
  (s in verts && d in verts) || return false

  @inbounds flist = g.fadjlist[s]
  findex = searchsortedfirst(flist,d)
  @inbounds (findex <= length(flist) && flist[findex] == d) && return false
  insert!(flist,findex,d)
  insert!(g.fweights[s],findex,Tv(fw))

  g.ne += 1

  @inbounds blist = g.badjlist[d]
  bindex = searchsortedfirst(blist,s)
  insert!(blist,bindex,s)
  insert!(g.bweights[d],bindex,Tv(bw))

  return true
end

function Graphs.add_edge!(g::WeightedSimpleDiGraph{Ti,Tv},e::Edge{Ti}) where {Ti,Tv}
  return add_edge!(g,e,one(Tv))
end

function Graphs.add_edge!(g::WeightedSimpleDiGraph{Ti,Tv},s::Integer,d::Integer,fw::Real,bw::Real=fw) where {Ti,Tv}
  return add_edge!(g,Edge{Ti}(Ti(s),Ti(d)),Tv(fw),Tv(bw))
end

function Graphs.rem_edge!(g::WeightedSimpleDiGraph{Ti},e::Edge{Ti}) where Ti
  s,d = Ti.(Tuple(e))
  verts = vertices(g)
  (s in verts && d in verts) || return false

  @inbounds flist = g.fadjlist[s]
  findex = searchsortedfirst(flist,d)
  @inbounds (findex <= length(flist) && flist[findex] == d) || return false
  deleteat!(flist,findex)
  deleteat!(g.fweights[s],findex)

  g.ne -= 1

  @inbounds blist = g.badjlist[d]
  bindex = searchsortedfirst(blist,s)
  deleteat!(blist,bindex)
  deleteat!(g.bweights[d],bindex)

  return true
end

function Graphs.add_vertex!(g::WeightedSimpleDiGraph{Ti,Tv}) where {Ti,Tv}
  (nv(g) + one(Ti) <= nv(g)) && return false
  push!(g.fadjlist,Vector{Ti}())
  push!(g.badjlist,Vector{Ti}())
  push!(g.fweights,Vector{Tv}())
  push!(g.bweights,Vector{Tv}())
  return true
end

# weight accessors

"""
    get_weight(g::WeightedSimpleDiGraph,s,d) -> Real

Forward weight of the edge `s -> d` (i.e. the value stored in
`fweights[s]`), or `zero(Tv)` if the edge does not exist.
"""
function get_weight(g::WeightedSimpleDiGraph{Ti,Tv},s::Integer,d::Integer) where {Ti,Tv}
  verts = vertices(g)
  (s in verts && d in verts) || return zero(Tv)
  @inbounds list = g.fadjlist[s]
  index = searchsortedfirst(list,d)
  @inbounds (index <= length(list) && list[index] == d) || return zero(Tv)
  return @inbounds g.fweights[s][index]
end

get_weight(g::WeightedSimpleDiGraph,e::Edge) = get_weight(g,src(e),dst(e))

function get_edge_weights(g::AbstractGraph)
  es = edges(g)
  map(e -> get_weight(g,e),es)
end

"""
    out_weights(g::WeightedSimpleDiGraph,v) -> Vector

Forward weights of the outgoing edges of `v`, in the same order as
`outneighbors(g,v)`.
"""
out_weights(g::WeightedSimpleDiGraph,v::Integer) = g.fweights[v]

"""
    in_weights(g::WeightedSimpleDiGraph,v) -> Vector

Backward weights of the incoming edges of `v`, in the same order as
`inneighbors(g,v)`.
"""
in_weights(g::WeightedSimpleDiGraph,v::Integer) = g.bweights[v]

function Graphs.weights(g::WeightedSimpleDiGraph{Ti,Tv}) where {Ti,Tv}
  n = nv(g)
  I = Ti[]
  J = Ti[]
  V = Tv[]
  for s in vertices(g)
    for (k,d) in enumerate(g.fadjlist[s])
      push!(I,s)
      push!(J,d)
      push!(V,g.fweights[s][k])
    end
  end
  return sparse(I,J,V,n,n)
end

# struct BipartiteGraph{Ta,Tb,A<:AbstractSimpleGraph{Ta},B<:AbstractSimpleGraph{Tb}} <: AbstractSimpleGraph{Ta}
#   in_graph::A
#   out_graph::B
# end

# Graphs.edgetype(::BipartiteGraph{Ti}) where Ti = Edge{Ti}
# Graphs.is_directed(::Type{<:BipartiteGraph{Ta,Tb,A}}) where {Ta,Tb,A} = Graphs.is_directed(A)

# SimpleGraphs.badj(g::BipartiteGraph) = SimpleGraphs.badj(g.in_graph)
# SimpleGraphs.badj(g::BipartiteGraph,v::Integer) = SimpleGraphs.badj(g.in_graph,v)

# function Base.copy(g::BipartiteGraph)
#   BipartiteGraph(copy(g.in_graph),copy(g.out_graph))
# end

# function Base.:(==)(g::BipartiteGraph,h::BipartiteGraph)
#   g.in_graph == h.in_graph && g.out_graph == h.out_graph
# end

# function Graphs.has_edge(g::BipartiteGraph{Ti},e::Edge{Ti}) where Ti
#   has_edge(g.in_graph,e)
# end

# function Graphs.add_edge!(g::BipartiteGraph{Ti},e::Edge{Ti},args...) where Ti
#   add_edge!(g.in_graph,e,args...)
# end

# function Graphs.add_edge!(g::BipartiteGraph,s::Integer,d::Integer,args...)
#   add_edge!(g.in_graph,s,d,args...)
# end

# function Graphs.rem_edge!(g::BipartiteGraph{Ti},e::Edge{Ti}) where Ti
#   rem_edge!(g.in_graph,e)
# end


# function Graphs.add_vertex!(g::BipartiteGraph)
#   add_vertex!(g.in_graph)
# end

# function get_weight(g::BipartiteGraph,args...)
#   get_weight(g.in_graph,args...)
# end

# out_weights(g::BipartiteGraph,v::Integer) = out_weights(g.in_graph,v)
# in_weights(g::BipartiteGraph,v::Integer) = in_weights(g.in_graph,v)
# Graphs.weights(g::BipartiteGraph) = Graphs.weights(g.in_graph)

"""
    struct NystromSubgraph{Ti,A<:AbstractGraph{Ti},B<:AbstractVector{<:Integer}} <: AbstractSimpleGraph{Ti}
      graph::A
      vertex_map::B
    end
"""
struct NystromSubgraph{Ti,A<:AbstractGraph{Ti},B<:AbstractVector{<:Integer}} <: AbstractSimpleGraph{Ti}
  graph::A
  vertex_map::B
end

function NystromSubgraph(rng::AbstractRNG,g::AbstractGraph;subgraph_size=100)
  i = randperm(rng,nv(g))
  indices = view(i,1:subgraph_size)
  g′,vmap = induced_subgraph(g,indices)
  NystromSubgraph(g′,vmap)
end

function NystromSubgraph(g::AbstractGraph;kwargs...)
  NystromSubgraph(Random.default_rng(),g;kwargs...)
end

Graphs.edgetype(::NystromSubgraph{Ti}) where Ti = Edge{Ti}
Graphs.is_directed(g::NystromSubgraph) = is_directed(g.graph)

SimpleGraphs.badj(g::NystromSubgraph) = SimpleGraphs.badj(g.graph)
SimpleGraphs.badj(g::NystromSubgraph,v::Integer) = SimpleGraphs.badj(g.graph,v)

function Base.copy(g::NystromSubgraph)
  NystromSubgraph(copy(g.graph),copy(g.vertex_map))
end

function Base.:(==)(g::NystromSubgraph,h::NystromSubgraph)
  g.graph == h.graph && g.vertex_map == h.vertex_map
end

function Graphs.has_edge(g::NystromSubgraph{Ti},e::Edge{Ti}) where Ti
  has_edge(g.graph,e)
end

function Graphs.add_edge!(g::NystromSubgraph{Ti},e::Edge{Ti},fw::Real,bw::Real=fw) where Ti
  add_edge!(g.graph,e,fw,bw)
end

function Graphs.add_edge!(g::NystromSubgraph{Ti},e::Edge{Ti}) where Ti
  add_edge!(g.graph,e)
end

function Graphs.add_edge!(g::NystromSubgraph{Ti},s::Integer,d::Integer,fw::Real,bw::Real=fw) where Ti
  add_edge!(g.graph,s,d,fw,bw)
end

function Graphs.rem_edge!(g::NystromSubgraph{Ti},e::Edge{Ti}) where Ti
  rem_edge!(g.graph,e)
end

function Graphs.add_vertex!(g::NystromSubgraph)
  add_vertex!(g.graph)
end

function Graphs.weights(g::NystromSubgraph)
  weights(g.graph)
end

# utils

function build_graph(coords::AbstractVector;kwargs...)
  data = map(x -> SVector(Tuple(x)),coords)
  tree = BallTree(data)
  g = WeightedSimpleDiGraph(length(coords))
  build_graph!(g,tree,coords;kwargs...)
  return g
end

function build_bipartite_graph(in_coords::AbstractVector,out_coords::AbstractVector;kwargs...)
  out_data = map(x -> SVector(Tuple(x)),out_coords)
  out_tree = BallTree(out_data)
  g = WeightedSimpleDiGraph(length(in_coords))
  build_graph!(g,out_tree,in_coords;kwargs...)
  return g
end

function build_graph!(
  g::AbstractGraph,
  tree::NNTree,
  coords::AbstractVector{<:Point{D,T}};
  radius=1.0,scale=10
  ) where {D,T}

  # Scale tolerance with coordinate precision and magnitude so exact distance edges are not dropped
  r = float(radius)
  rtol = r + scale * max(eps(r),eps(T))
  for (i,coord) in enumerate(coords)
    q = SVector(Tuple(coord))
    neighbors = inrange(tree,q,rtol)
    for neighbor in neighbors
      w = norm(coord - coords[neighbor])
      add_edge!(g,i,neighbor,w)
    end
  end
  g
end

function build_bipartite_graph(in_coords::AbstractVector,out_coords::AbstractVector;radius=1.0,scale=10)
  out_data = map(x -> SVector(Tuple(x)),out_coords)
  out_tree = BallTree(out_data)
  rtol = _radius_tol(radius,out_coords;scale)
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
  I,J,W 
end