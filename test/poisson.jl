using DrWatson
using Gridap
using GridapROMs
using GridapROMs.RBSteady
using NonlinearROMs
using Test

pdomain = (1,10,1,10,1,10)
pspace = ParamSpace(pdomain)

N = 20
domain = (0,1,0,1)
partition = (N,N)
model = CartesianDiscreteModel(domain,partition)

order = 1
degree = 2*order

Ω = Triangulation(model)
dΩ = Measure(Ω,degree)
Γn = BoundaryTriangulation(model,tags=[8])
dΓn = Measure(Γn,degree)

a(μ) = x -> exp(-x[1]/sum(μ))
aμ(μ) = parameterise(a,μ)

f(μ) = x -> 1.
fμ(μ) = parameterise(f,μ)

g(μ) = x -> μ[1]*exp(-x[1]/μ[2])
gμ(μ) = parameterise(g,μ)

h(μ) = x -> abs(cos(μ[3]*x[2]))
hμ(μ) = parameterise(h,μ)

stiffness(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u))dΩ
rhs(μ,v) = ∫(fμ(μ)*v)dΩ + ∫(hμ(μ)*v)dΓn

reffe = ReferenceFE(lagrangian,Float64,order)
test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
trial = ParamTrialFESpace(test,gμ)

feop = LinearParamFEOperator(rhs,stiffness,pspace,trial,test)
fesolver = LinearFESolver(LUSolver())

# FE quantities (snapshots)

μ_train = realisation(pspace;nparams=50)
uhμ_train = solve(fesolver,feop,μ_train)

μ = realisation(pspace;nparams=1)
uhμ = solve(fesolver,feop,μ)

dir = datadir("poisson")

features(μ) = FeatureBundle((aμ(μ),fμ(μ),gμ(μ),hμ(μ)))
points = EvaluationPoints(test)

# The loss is assembled on `test` itself here (the simplest, best-behaved
# choice: same mesh, same order as the training/prediction space). A loss on
# a genuinely different (e.g. finer) mesh is a harder case -- see
# test/projections.jl, "loss on a finer mesh than the training points".
loss_projection = RieszProjection(test,points)
loss = ProjectionLoss(test;loss_projection)
out_projection = Projection(trial(μ),points)

@testset "Poisson: GNO (radius graph)" begin
  graph = build_graph(points;radius=1/N)
  meas1 = InducedMeasure(graph)
  model1 = KernelNeuralModel(meas1;hidden_layers=(16,16),activation=tanh)
  solver1 = NeuralSolver(model1;epochs=200,loss,print_every=50)
  op1 = neural_operator(solver1,features(μ_train),uhμ_train,points)
  pred1 = solve(solver1,op1,features(μ),points)

  @test size(pred1) == (1,NonlinearROMs.num_points(points),1)

  pred1_uhμ = interpolate(out_projection,pred1)
  visualise(dir,uhμ,pred1_uhμ;variable_name="uh_gno")
end

@testset "Poisson: FNO (spectral kernel)" begin
  model2 = KernelNeuralModel(FourierStyle(truncation=12);hidden_layers=(16,16),activation=tanh)
  solver2 = NeuralSolver(model2;epochs=200,loss,print_every=50)
  op2 = neural_operator(solver2,features(μ_train),uhμ_train,points)
  pred2 = solve(solver2,op2,features(μ),points)

  @test size(pred2) == (1,NonlinearROMs.num_points(points),1)

  pred2_uhμ = interpolate(out_projection,pred2)
  visualise(dir,uhμ,pred2_uhμ;variable_name="uh_fno")
end

@testset "Poisson: projection to an integration space" begin
  integr_space = TestFESpace(Ω,reffe;conformity=:L2)
  integr_projection = Projection(integr_space,points)
  neural_loss_projection = loss_projection ∘ integr_projection
  loss = ProjectionLoss(test;loss_projection,neural_loss_projection)
  meas3 = InducedMeasure(integr_projection)
  model3 = KernelNeuralModel(meas3;hidden_layers=(16,16),activation=tanh)
  solver3 = NeuralSolver(model3;epochs=200,loss,print_every=50)
  op3 = neural_operator(solver3,features(μ_train),uhμ_train,points)
  pred3 = solve(solver3,op3,features(μ),points)

  @test size(pred3) == (1,NonlinearROMs.num_points(points),1)

  pred3_uhμ = interpolate(out_projection,pred3)
  visualise(dir,uhμ,pred3_uhμ;variable_name="uh_proj")
end

μ_diagnose = realisation(pspace;nparams=20,sampling=:uniform)
uhμ_diagnose = solve(fesolver,feop,μ_diagnose)
d = diagnose(solver3,op3,features(μ_diagnose),uhμ_diagnose,points)