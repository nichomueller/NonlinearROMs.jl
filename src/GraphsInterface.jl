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

"""
    abstract type LandmarkSampling end

Strategy for selecting the landmarks of a Nyström graph (see
[`select_landmarks`](@ref)): a subset of the points over which the kernel
integral is computed.
"""
abstract type LandmarkSampling end

"""
    struct RandomSampling <: LandmarkSampling end

Landmarks drawn uniformly at random, without replacement.
"""
struct RandomSampling <: LandmarkSampling end

"""
    struct FarthestPointSampling <: LandmarkSampling end

Greedy farthest-point sampling: the first landmark is the point closest to the
centroid of the points, every next one the point farthest from the landmarks
selected so far. Deterministic; the largest distance from a point to its closest
landmark is within a factor 2 of the smallest achievable with the same number of
landmarks. Costs `O(N*n)` for `N` points and `n` landmarks.
"""
struct FarthestPointSampling <: LandmarkSampling end

"""
    struct KMeansSampling <: LandmarkSampling
      maxiter::Int
    end

k-means clustering of the points, every centroid replaced by its closest point:
the landmarks follow the density of the points. Two centroids may share their
closest point, in which case fewer landmarks than requested are returned.
"""
struct KMeansSampling <: LandmarkSampling
  maxiter::Int
end

KMeansSampling(;maxiter=100) = KMeansSampling(maxiter)

"""
    select_landmarks(coords,n;sampling=FarthestPointSampling(),rng=Random.default_rng())
      -> Vector{Int}

Ids of `n` landmarks among `coords` (at most `n` for [`KMeansSampling`](@ref)),
selected with `sampling`.
"""
function select_landmarks(
  coords::AbstractVector{<:Point},
  n::Integer;
  sampling::LandmarkSampling=FarthestPointSampling(),
  rng::AbstractRNG=Random.default_rng()
  )

  @check 1 <= n <= length(coords) "The number of landmarks must be in 1:$(length(coords)), got $n"
  _select_landmarks(sampling,rng,coords,n)
end

"""
    build_graph(coords,landmarks::AbstractVector{<:Integer};radius=1.0,scale=10) -> WeightedGraph

Nyström graph on `coords`: an edge `landmarks[k] -> i` for every point `i` and
landmark within `radius` of it, so that the kernel integral at every point is
the mean over the landmarks in its ball,
`(K v)(x) ≈ 1/|L(x)| Σ_{y ∈ L(x)} κ(x,y,...) v(y)`. The vertices are all the
points, with their original ids (the landmark ids are the sources of the edges),
so the graph is used as any radius graph: the data lives at every point, and no
map between the landmarks and the points is needed.

A point with no landmark within `radius` is connected to its closest landmark,
so every vertex has at least one incoming edge; a radius larger than the
largest distance from a point to its closest landmark avoids this. The edge
weights are the edge lengths divided by the longest one, as in
[`build_graph`](@ref)`(coords)`.
"""
function build_graph(
  coords::AbstractVector{<:Point{D}},
  landmarks::AbstractVector{<:Integer};
  radius=1.0,
  scale=10
  ) where D

  @check allunique(landmarks) "The landmarks must be unique"
  @check all(l -> 1 <= l <= length(coords),landmarks) "The landmarks must be ids of the points"
  r = float(radius)
  cmax = isempty(coords) ? zero(r) : maximum(norm,coords)
  rtol = r + scale*max(eps(r),eps(float(cmax)))

  x = map(c -> SVector(Tuple(c)),coords)
  tree = BallTree(x[landmarks])

  I = Int[]
  J = Int[]
  W = TData[]
  for (i,xi) in enumerate(x)
    near = inrange(tree,xi,rtol)
    isempty(near) && (near = first(knn(tree,xi,1)))
    for k in near
      push!(I,landmarks[k])
      push!(J,i)
      push!(W,norm(xi-x[landmarks[k]]))
    end
  end

  wmax = maximum(W;init=zero(TData))
  wmax > 0 && (W ./= wmax)
  WeightedGraph{D}(I,J,W,length(coords))
end

"""
    build_nystrom_graph(coords;num_landmarks,radius=1.0,sampling=FarthestPointSampling(),
      rng=Random.default_rng(),scale=10) -> WeightedGraph

[`build_graph`](@ref)`(coords,landmarks)` with `num_landmarks` landmarks selected
by [`select_landmarks`](@ref).
"""
function build_nystrom_graph(
  coords::AbstractVector{<:Point};
  num_landmarks::Integer,
  sampling::LandmarkSampling=FarthestPointSampling(),
  rng::AbstractRNG=Random.default_rng(),
  kwargs...
  )

  landmarks = select_landmarks(coords,num_landmarks;sampling,rng)
  build_graph(coords,landmarks;kwargs...)
end

# utils

function _select_landmarks(::LandmarkSampling,rng,coords,n)
  @abstractmethod
end

function _select_landmarks(::RandomSampling,rng,coords,n)
  sort(randperm(rng,length(coords))[1:n])
end

function _select_landmarks(::FarthestPointSampling,rng,coords,n)
  x = map(c -> SVector(Tuple(c)),coords)
  xc = sum(x)/length(x)
  start = argmin(map(xi -> norm(xi-xc),x))
  ids = [start]
  dist = map(xi -> norm(xi-x[start]),x) # distance to the closest landmark
  for _ in 2:n
    next = argmax(dist)
    push!(ids,next)
    for i in eachindex(x)
      dist[i] = min(dist[i],norm(x[i]-x[next]))
    end
  end
  ids
end

function _select_landmarks(s::KMeansSampling,rng,coords,n)
  x = reduce(hcat,map(c -> collect(Tuple(c)),coords))
  centers = kmeans(x,n;maxiter=s.maxiter,rng).centers
  tree = KDTree(x)
  ids,_ = knn(tree,centers,1)
  sort(unique(first.(ids)))
end