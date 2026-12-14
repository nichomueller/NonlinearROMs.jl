using Test
using Gridap
using GridapROMs
using GridapROMs.ParamDataStructures
using LinearAlgebra
using NonlinearROMs
using Random

import NonlinearROMs: fetch_data_from_stats,denormalise!

# Latent space diagnostics: the metrics on fields with known values, then a trained
# operator, which the diagnostic wrapper must not change

@testset "Metrics on known fields" begin
  Random.seed!(1)

  @testset "branch_ratio" begin
    v = ones(2,5,3)
    @test branch_ratio((v=v,Kv=2 .* v,Wv=v)) ≈ 2
  end

  @testset "effective_rank" begin
    # every channel is a multiple of the same field
    f = randn(1,500,3)
    @test effective_rank([1.0,-2.0,0.5] .* f) ≈ 1 atol=1e-8
    # uncorrelated channels with equal variances
    @test effective_rank(randn(4,5000,3)) ≈ 4 rtol=0.05
    # constant channels
    @test effective_rank(fill(0.3,3,10,2)) == 0
    # the NamedTuple method reads the output of the layer
    @test effective_rank((v=[1.0,-2.0,0.5] .* f,)) ≈ 1 atol=1e-8
  end

  @testset "saturation" begin
    v = reshape([0.99,-0.99,0.1,-0.5],1,4,1)
    @test saturation(v) == 0.5
    @test saturation(v;threshold=0.05) == 1
  end

  @testset "probe_r2" begin
    v = randn(3,200,6)
    A = [1.0 -2.0 0.5]
    # an affine map of the channels, the same at every point, is recovered exactly
    u = similar(v,1,200,6)
    for k in 1:6
      u[:,:,k] = A*v[:,:,k] .+ 0.3
    end
    @test probe_r2(v,u) ≈ 1 atol=1e-6

    # a target independent of the latent field cannot be predicted
    @test probe_r2(v,randn(1,200,6)) < 0.1

    # the masked out entries are ignored
    mask = trues(1,200,6)
    mask[1,1:50,:] .= false
    ugarbage = copy(u)
    ugarbage[:,1:50,:] .= randn(1,50,6)
    @test probe_r2(v,ugarbage) < 0.9
    @test probe_r2(v,ugarbage,mask) ≈ 1 atol=1e-6

    # leave-one-out needs at least two samples
    @test_throws AssertionError probe_r2(v[:,:,1:1],u[:,:,1:1])
  end
end

# a trained operator on a small Poisson problem

pspace = ParamSpace((1,10,1,10,1,10))

N = 8
model = CartesianDiscreteModel((0,1,0,1),(N,N))
order = 1
Ω = Triangulation(model)
dΩ = Measure(Ω,2*order)

a(μ) = x -> exp(-x[1]/sum(μ))
aμ(μ) = parameterise(a,μ)
f(μ) = x -> μ[3]
fμ(μ) = parameterise(f,μ)
g(μ) = x -> μ[1]*exp(-x[1]/μ[2])
gμ(μ) = parameterise(g,μ)

stiffness(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u))dΩ
rhs(μ,v) = ∫(fμ(μ)*v)dΩ

reffe = ReferenceFE(lagrangian,Float64,order)
test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
trial = ParamTrialFESpace(test,gμ)
feop = LinearParamFEOperator(rhs,stiffness,pspace,trial,test)
fesolver = LinearFESolver(LUSolver())

μ_train = realisation(pspace;nparams=20)
uhμ_train = solve(fesolver,feop,μ_train)

# held out from the training
μ_diagnose = realisation(pspace;nparams=10,sampling=:uniform)
uhμ_diagnose = solve(fesolver,feop,μ_diagnose)

features(μ) = FeatureBundle((aμ(μ),fμ(μ),gμ(μ)))
points = EvaluationPoints(test)

# two kernel layers
nkernel = 2
nmodel = KernelNeuralModel(InducedMeasure(build_graph(points;radius=1/N));hidden_layers=(8,8,8),activation=tanh)
solver = NeuralSolver(nmodel;epochs=20,print_every=10)
op = neural_operator(solver,features(μ_train),uhμ_train,points)

@testset "The diagnostic wrapper does not change the operator" begin
  pred = solve(solver,op,features(μ_diagnose),points)

  dop = diagnose(op)
  data = fetch_data_from_stats(solver,features(μ_diagnose),points,op.stats)
  out,st = dop.chain(data,dop.parameters,dop.states)
  denormalise!(out,op.stats)
  @test out ≈ pred

  layers = filter(k -> haskey(st[k],:diagnostics),keys(st))
  @test length(layers) == nkernel

  for k in layers
    d = st[k].diagnostics
    @test size(d.v) == size(d.Kv) == size(d.Wv) == (8,NonlinearROMs.num_points(points),num_params(μ_diagnose))
    # the reported fields are the ones the layer combines
    @test d.v ≈ tanh.(d.Wv .+ d.Kv .+ dop.parameters[k].bias)
  end
end

@testset "Diagnostics of a trained operator" begin
  d = diagnose(solver,op,features(μ_diagnose),points)
  @test keys(d) == (:Branch_Ratio,:Effective_Rank,:Saturation)
  @test all(m -> length(m) == nkernel,d)
  @test all(r -> isfinite(r) && r ≥ 0,d.Branch_Ratio)
  @test all(r -> 0 ≤ r ≤ 8,d.Effective_Rank)
  @test all(s -> 0 ≤ s ≤ 1,d.Saturation)

  # with the reference solution, the linear probe is added
  do_ = diagnose(solver,op,features(μ_diagnose),uhμ_diagnose,points)
  @test keys(do_) == (:Branch_Ratio,:Effective_Rank,:Saturation,:Probe_R2)
  @test all(r -> isfinite(r) && r ≤ 1,do_.Probe_R2)
  # the other metrics do not depend on the output
  @test do_.Branch_Ratio == d.Branch_Ratio
  @test do_.Effective_Rank == d.Effective_Rank
end
