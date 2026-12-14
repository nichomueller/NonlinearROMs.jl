using Test
using Gridap
using Gridap.Algebra
using Gridap.FESpaces
using GridapROMs
using GridapROMs.ParamDataStructures
using GridapROMs.RBSteady
using LinearAlgebra
using NonlinearROMs
using Random

import Lux
import NonlinearROMs: batch_loss,batch_values,set_normalisation,fetch_data_and_stats,project_targets

# small Poisson problem, with a parametric stiffness, forcing and Dirichlet datum

pspace = ParamSpace((1,10,1,10,1,10))

N = 6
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

μ = realisation(pspace;nparams=6)
uhμ = solve(LinearFESolver(LUSolver()),feop,μ)

features(μ) = FeatureBundle((aμ(μ),fμ(μ),gμ(μ)))
points = EvaluationPoints(test)
data_loss = ProjectionLoss(test;loss_projection=RieszProjection(test,points))

nmodel = KernelNeuralModel(InducedMeasure(build_graph(points;radius=1/N));hidden_layers=(8,8),activation=tanh)
data,stats = fetch_data_and_stats(NeuralSolver(nmodel;epochs=1),features(μ),uhμ,points)
y = data.output # normalised snapshots

# value of the physical term alone, on the samples `index`
function physical_loss(loss,ŷ,index)
  hloss = set_normalisation(loss,stats)
  _,A,r₀ = batch_values(hloss,index)
  NonlinearROMs._batch_residual(hloss.metadata,ŷ,A,r₀)
end

# reference value, computed in double precision from the free DoFs of the perturbation:
# the snapshots solve the problem, so the residual of u+δ is A(μ)δ
function reference_loss(δ,index,X)
  op = parameterise(get_algebraic_operator(feop),μ)
  x = zero_initial_guess(op)
  A = jacobian(op,x)
  σ = only(stats.output_score.σ)
  nf = num_free_dofs(test)
  vals = map(enumerate(index)) do (k,i)
    r = param_getindex(A,i)*(σ .* Float64.(δ[1,1:nf,k]))
    r⋅(X\r)
  end
  sum(vals)/length(index)
end

ns = num_params(μ)
X_h1 = Matrix(RBSteady.assemble_operator(H1(),feop))
X_l2 = Matrix(RBSteady.assemble_operator(L2(),feop))
h1_loss = PhysicsInformedLoss(feop,data_loss,μ,points)
l2_loss = PhysicsInformedLoss(feop,data_loss,μ,points;style=L2())

Random.seed!(1)
δ = 0.1f0 .* randn(Float32,size(y))

# a shuffled, partial batch: each sample must be paired with its own matrix and vector
@testset "Residual against Gridap, batch $index" for index in (collect(1:ns),[5,2,4])
  yb = y[:,:,index]
  δb = δ[:,:,index]
  for (loss,Y) in ((h1_loss,X_h1),(l2_loss,X_l2))
    ref = reference_loss(δb,index,Y)
    @test physical_loss(loss,yb .+ δb,index) ≈ ref rtol=1e-2
    # the snapshots have a zero residual, up to single precision
    @test physical_loss(loss,yb,index) < 1e-6*ref
  end
end

@testset "Wrong pairing of samples and parameters is detected" begin
  @test physical_loss(h1_loss,y[:,:,[1,2]],[2,1]) > 1e3*physical_loss(h1_loss,y[:,:,[1,2]],[1,2])
end

@testset "Data and physical terms are added" begin
  λ = 0.5
  loss = set_normalisation(PhysicsInformedLoss(feop,data_loss,μ,points;λ),stats)
  index = [3,1]
  ŷ = y[:,:,index] .+ δ[:,:,index]
  t = project_targets(loss,y)[:,:,index]
  total = batch_loss(loss,ŷ,t,batch_values(loss,index))
  @test total ≈ data_loss(ŷ,t) + λ*physical_loss(h1_loss,ŷ,index) rtol=1e-4
  # the residual needs the batch values
  @test_throws ErrorException loss(ŷ,t)
end

@testset "Training, batch size $batch_size" for batch_size in (0,2)
  loss = PhysicsInformedLoss(feop,data_loss,μ,points;λ=0.1)
  solver = NeuralSolver(nmodel;epochs=20,batch_size,loss,print_every=10)
  op = neural_operator(solver,features(μ),uhμ,points)
  pred = solve(solver,op,features(μ),points)
  @test size(pred) == (1,NonlinearROMs.num_points(points),ns)
  @test all(isfinite,pred)
end

@testset "Nonlinear problems are not supported" begin
  res(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u) - fμ(μ)*v)dΩ
  nlfeop = ParamFEOperator(res,pspace,trial,test)
  @test_throws ErrorException PhysicsInformedLoss(nlfeop,data_loss,μ,points)
end
