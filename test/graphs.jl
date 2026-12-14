using Test
using LinearAlgebra
using Random
using Gridap
using NonlinearROMs

using NonlinearROMs: WeightedGraph,
  num_vertices,num_edges,
  get_src_ids,get_dst_ids,get_edge_weights,
  has_edge,outneighbors,inneighbors,out_weights,in_weights,
  TData

@testset "WeightedGraph" begin
  g = build_graph([Point(0.0,0.0),Point(1.0,0.0),Point(2.0,0.0)];radius=1.0)

  @test num_vertices(g) == 3
  @test num_edges(g) > 0

  # self-loops are always present (distance 0 is always within radius)
  @test has_edge(g,1,1)
  @test has_edge(g,2,2)
  @test has_edge(g,3,3)
  @test has_edge(g,1,2)
  @test has_edge(g,2,3)
  @test !has_edge(g,1,3)  # distance 2 > radius 1

  @test sort(outneighbors(g,2)) == [1,2,3]
  @test sort(inneighbors(g,2)) == [1,2,3]
  @test length(out_weights(g,2)) == length(outneighbors(g,2))
  @test all(w -> w <= 1.0+1e-5,get_edge_weights(g))  # weights are stored as TData (Float32)

  h = copy(g)
  @test h.src_ids == g.src_ids && h.src_ids !== g.src_ids  # deep copy

  # the vertex count is explicit, or inferred from the largest vertex id
  @test num_vertices(WeightedGraph{2}([1,2],[2,1],TData[1,1],4)) == 4
  @test num_vertices(WeightedGraph{2}([1,2],[2,3],TData[1,1])) == 3
  @test_throws AssertionError WeightedGraph{2}([1,5],[2,1],TData[1,1],4)
end

@testset "build_graph" begin
  @testset "self graph on a uniform lattice" begin
    N = 10
    coords = [Point(i/N,j/N) for i in 0:N for j in 0:N]
    radius = 2/N
    g = build_graph(coords;radius=radius)

    @test num_vertices(g) == length(coords)
    @test num_edges(g) > 0

    @test maximum(get_edge_weights(g)) ≈ 1
    for s in 1:num_vertices(g)
      nbrs = outneighbors(g,s)
      ws = out_weights(g,s)
      @test length(nbrs) == length(ws)
      for (d,w) in zip(nbrs,ws)
        @test w <= 1 + 1e-5  # weights are stored as TData (Float32)
        @test w ≈ norm(coords[s]-coords[d])/radius atol=1e-5
      end
    end

    # exact-distance radius must give a uniform interior in-degree (13, incl.
    # self), without floating-point edge drops at the boundary of the ball
    int_ids = findall(p -> 0.2 <= p[1] <= 0.8 && 0.2 <= p[2] <= 0.8,coords)
    @test all(v -> length(inneighbors(g,v)) == 13,int_ids)

    # Float32 coordinates with a Float64 radius must behave the same way
    coords32 = map(p -> Point(Float32(p[1]),Float32(p[2])),coords)
    g32 = build_graph(coords32;radius=radius)
    @test all(v -> length(inneighbors(g32,v)) == 13,int_ids)
  end
end

@testset "Landmarks & Nyström graphs" begin
  N = 10
  coords = [Point(i/N,j/N) for i in 0:N for j in 0:N]
  npts = length(coords)
  n = 12

  # distance from every point to its closest landmark
  fill_distance(ids) = maximum(x -> minimum(l -> norm(x-coords[l]),ids),coords)

  for sampling in (RandomSampling(),FarthestPointSampling(),KMeansSampling())
    ids = select_landmarks(coords,n;sampling,rng=MersenneTwister(1))
    @test allunique(ids)
    @test all(i -> 1 <= i <= npts,ids)
    @test sampling isa KMeansSampling ? length(ids) <= n : length(ids) == n
  end

  # farthest-point sampling is deterministic, and covers the points at least as well as
  # random landmarks (here: much better)
  fps = select_landmarks(coords,n;sampling=FarthestPointSampling())
  @test fps == select_landmarks(coords,n;sampling=FarthestPointSampling())
  rnd = select_landmarks(coords,n;sampling=RandomSampling(),rng=MersenneTwister(1))
  @test fill_distance(fps) <= fill_distance(rnd)
  @test_throws AssertionError select_landmarks(coords,npts+1)

  # the sources are the landmarks, the destinations every point, with their original ids
  radius = 0.3
  g = build_graph(coords,fps;radius)
  @test num_vertices(g) == npts
  @test Set(get_src_ids(g)) ⊆ Set(fps)
  @test Set(get_dst_ids(g)) == Set(1:npts)

  # every edge joins a point to a landmark within the radius (or to its closest landmark,
  # when no landmark is within the radius), and every landmark within the radius is used
  wmax = maximum(k -> norm(coords[get_src_ids(g)[k]]-coords[get_dst_ids(g)[k]]),1:num_edges(g))
  for i in 1:npts
    srcs = inneighbors(g,i)
    near = filter(l -> norm(coords[l]-coords[i]) <= radius + 1e-10,fps)
    if isempty(near)
      @test srcs == [argmin(l -> norm(coords[l]-coords[i]),fps)]
    else
      @test sort(srcs) == sort(near)
    end
    for (s,w) in zip(srcs,in_weights(g,i))
      @test w ≈ norm(coords[s]-coords[i])/wmax atol=1e-5
    end
  end

  # a small radius leaves points without landmarks: they get their closest one
  g_small = build_graph(coords,fps;radius=0.01)
  @test all(i -> length(inneighbors(g_small,i)) == 1,1:npts)

  @test_throws AssertionError build_graph(coords,[1,1,2];radius)

  # the Nyström measure averages over the landmarks: constants are integrated exactly
  g_nys = build_nystrom_graph(coords;num_landmarks=n,radius)
  @test get_src_ids(g_nys) == get_src_ids(g)
  meas = NystromMeasure(coords;num_landmarks=n,radius)
  c = 1.5f0
  @test all(x -> isapprox(x,c;atol=1e-5),integration(fill(c,2,num_edges(meas),3),meas))
end

@testset "InducedMeasure, gather_data, scatter_data & attention" begin
  N = 6
  coords = [Point(i/N,j/N) for i in 0:N for j in 0:N]
  npts = length(coords)
  radius = 0.35
  g = build_graph(coords;radius=radius)

  # gather_data/scatter_data/attention run on an InducedMeasure, not a bare
  # graph -- PlainMP is requested explicitly here (vcat(src,dst,weight)) so
  # the assertions below do not depend on the default message_rule.
  gmeas = InducedMeasure(g;message_rule=PlainMP())

  src_ids = get_src_ids(gmeas)
  dst_ids = get_dst_ids(gmeas)
  edge_weights = get_edge_weights(gmeas)

  @test length(src_ids) == num_edges(g)
  @test length(dst_ids) == num_edges(g)
  @test length(edge_weights) == num_edges(g)

  @test all(i -> 1 <= i <= npts,src_ids)
  @test all(i -> 1 <= i <= npts,dst_ids)

  @test all(isfinite,edge_weights)
  @test minimum(edge_weights) >= 0.0

  for e_idx in eachindex(src_ids)
    @test has_edge(g,src_ids[e_idx],dst_ids[e_idx])
  end

  D,K = 4,3
  vals = rand(Float32,D,npts,K)
  gathered = gather_data(vals,gmeas)

  @test size(gathered) == (2D+1,num_edges(g),K)

  for e_idx in unique((1,max(1,num_edges(g)÷2),num_edges(g)))
    s,d,w = src_ids[e_idx],dst_ids[e_idx],edge_weights[e_idx]
    @test gathered[1:D,e_idx,:] ≈ vals[:,s,:]
    @test gathered[(D+1):(2D),e_idx,:] ≈ vals[:,d,:]
    @test all(x -> isapprox(x,w;atol=1e-6),gathered[2D+1,e_idx,:])
  end

  edge_vals = ones(Float32,D,num_edges(g),K)
  scattered = scatter_data(edge_vals,gmeas)

  @test size(scattered) == (D,npts,K)
  for v in 1:npts
    in_deg = Float32(length(inneighbors(g,v)))
    @test all(x -> isapprox(x,in_deg;atol=1e-5),scattered[:,v,:])
  end

  scores = randn(Float32,num_edges(g))
  α = NonlinearROMs.attention(scores,gmeas)

  @test length(α) == num_edges(g)
  @test all(isfinite,α)
  @test all(x -> x >= 0.0f0,α)

  # incoming attention weights must sum to one for each non-isolated vertex
  for v in 1:npts
    in_mask = findall(==(v),dst_ids)
    if !isempty(in_mask)
      @test sum(α[in_mask]) ≈ 1.0f0 atol=1e-5
    end
  end
end

@testset "MPRules (DifferenceMP, CompositeMP, PlainMP, AnchoredMP)" begin
  N = 5
  coords = [Point(i/N,j/N) for i in 0:N for j in 0:N]
  g = build_graph(coords;radius=0.35)
  src_ids = get_src_ids(g)
  dst_ids = get_dst_ids(g)
  w = get_edge_weights(g)

  D,N_,K = 3,num_vertices(g),2
  vals = rand(TData,D,N_,K)

  # DifferenceMP: src - dst (D channels)
  g_diff = gather_data(vals,InducedMeasure(g;message_rule=DifferenceMP()))
  @test size(g_diff) == (D,num_edges(g),K)
  @test g_diff[:,1,:] ≈ vals[:,src_ids[1],:] .- vals[:,dst_ids[1],:]

  # CompositeMP: [src - dst; dist] (D + 1 channels)
  g_comp = gather_data(vals,InducedMeasure(g;message_rule=CompositeMP()))
  @test size(g_comp) == (D+1,num_edges(g),K)
  @test g_comp[1:D,1,:] ≈ vals[:,src_ids[1],:] .- vals[:,dst_ids[1],:]
  @test all(x -> isapprox(x,w[1];atol=1e-6),g_comp[D+1,1,:])

  # PlainMP: [src; dst; dist] (2D + 1 channels)
  g_plain = gather_data(vals,InducedMeasure(g;message_rule=PlainMP()))
  @test size(g_plain) == (2D+1,num_edges(g),K)

  # AnchoredMP: [dst; src - dst; dist] (2D + 1 channels)
  g_anch = gather_data(vals,InducedMeasure(g;message_rule=AnchoredMP()))
  @test size(g_anch) == (2D+1,num_edges(g),K)
  @test g_anch[1:D,1,:] ≈ vals[:,dst_ids[1],:]
  @test g_anch[(D+1):(2D),1,:] ≈ vals[:,src_ids[1],:] .- vals[:,dst_ids[1],:]
  @test all(x -> isapprox(x,w[1];atol=1e-6),g_anch[2D+1,1,:])
end
