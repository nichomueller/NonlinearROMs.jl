using DrWatson
using Gridap
using GridapROMs
using GridapROMs.RBSteady
using NonlinearROMs
using Test

pdomain = (1,10,-1,5,1,2)
pspace = ParamSpace(pdomain)

L,H = 1,1
N = 8
domain = (0,L,0,H)
partition = (N,N)
model = CartesianDiscreteModel(domain,partition)

order = 2
degree = 2*order

Ω = Triangulation(model)
dΩ = Measure(Ω,degree)

a(μ) = x -> μ[1]*exp(-x[1])
aμ(μ) = parameterise(a,μ)

f(x) = VectorValue(0.0,0.0)

g(μ) = x -> VectorValue(-(μ[2]*x[2]+μ[3])*x[2]*(1.0-x[2]),0.0)*(x[1]==0.0)
gμ(μ) = parameterise(g,μ)

stiffness(μ,(u,p),(v,q)) = ∫(aμ(μ)*∇(v)⊙∇(u))dΩ - ∫(p*(∇⋅(v)))dΩ + ∫(q*(∇⋅(u)))dΩ
rhs(μ,(v,q)) = ∫(f⋅v)dΩ

reffe_u = ReferenceFE(lagrangian,VectorValue{2,Float64},order)
reffe_p = ReferenceFE(lagrangian,Float64,order-1)
test_u = TestFESpace(Ω,reffe_u;conformity=:H1,dirichlet_tags=[1,2,3,4,5,6,7])
test_p = TestFESpace(Ω,reffe_p;conformity=:H1)
trial_u = ParamTrialFESpace(test_u,gμ)
trial_p = ParamTrialFESpace(test_p)
test = MultiFieldFESpace([test_u,test_p])
trial = MultiFieldFESpace([trial_u,trial_p])

feop = LinearParamFEOperator(rhs,stiffness,pspace,trial,test)
fesolver = LinearFESolver(LUSolver())

# FE quantities (snapshots)

μ_train = realisation(pspace;nparams=50)
uhμ_train = solve(fesolver,feop,μ_train)

μ = realisation(pspace;nparams=1)
uhμ = solve(fesolver,feop,μ)

points = EvaluationPoints(test_p)
loss_proj = Projection(test_p,points)
loss = ProjectionLoss(test_p;loss_proj)
out_projection = Projection(trial(μ),points)

features(μ) = FeatureBundle((aμ(μ),gμ(μ)))

@testset "Poisson: Gridap-based kernel measure (FE quadrature/mass matrix)" begin
  meas1 = InducedMeasure(test)
  model1 = KernelNeuralModel(meas1;hidden_layers=(16,16),activation=tanh)
  solver1 = NeuralSolver(model1;epochs=200,loss,print_every=50)
  op1 = neural_operator(solver1,features(μ_train),uhμ_train,points)
  pred1 = solve(solver1,op1,features(μ),points)

  @test size(pred1) == (1,NonlinearROMs.num_points(points),1)
  @test all(isfinite,pred1)

  pred1_uhμ = interpolate(out_projection(μ),pred1)
  visualise(dir,uhμ,pred1_uhμ;variable_name="uh_gridap")
end

@testset "Poisson: GNO (radius graph)" begin
  graph = build_graph(points;radius=1/N)
  meas2 = InducedMeasure(graph;coord_dims=2)
  model2 = KernelNeuralModel(meas2;hidden_layers=(16,16),activation=tanh)
  solver2 = NeuralSolver(model2;epochs=200,loss,print_every=50)
  op2 = neural_operator(solver2,features(μ_train),uhμ_train,points)
  pred2 = solve(solver2,op2,features(μ),points)

  @test size(pred2) == (1,NonlinearROMs.num_points(points),1)
  @test all(isfinite,pred2)

  pred2_uhμ = interpolate(out_projection(μ),pred2)
  visualise(dir,uhμ,pred2_uhμ;variable_name="uh_gno")
end

@testset "Poisson: FNO (spectral kernel)" begin
  model3 = KernelNeuralModel(FourierStyle(truncation=12);hidden_layers=(16,16),activation=tanh)
  solver3 = NeuralSolver(model3;epochs=200,loss,print_every=50)
  op3 = neural_operator(solver3,features(μ_train),uhμ_train,points)
  pred3 = solve(solver3,op3,features(μ),points)

  @test size(pred3) == (1,NonlinearROMs.num_points(points),1)
  @test all(isfinite,pred3)

  pred3_uhμ = interpolate(out_projection(μ),pred3)
  visualise(dir,uhμ,pred3_uhμ;variable_name="uh_fno")
end