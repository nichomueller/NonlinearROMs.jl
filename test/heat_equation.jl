using Test
using Gridap
using GridapROMs
using GridapROMs.ParamDataStructures
using GridapROMs.RBSteady
using NonlinearROMs
using DrWatson

θ = 0.5
dt = 0.01
t0 = 0.0
tf = 10*dt
tdomain = t0:dt:tf
pdomain = (1,10,1,10,1,10)
ptspace = TransientParamSpace(pdomain,tdomain)

L,W = 1,1
N = 5
domain = (0,L,0,W)
partition = (N,N)
model = CartesianDiscreteModel(domain,partition)

order = 1
degree = 2*order

Ω = Triangulation(model)
dΩ = Measure(Ω,degree)
Γn = BoundaryTriangulation(model,tags=[8])
dΓn = Measure(Γn,degree)

a(μ,t) = x -> 1+exp(-sin(t)^2*x[1]/sum(μ))
aμt(μ,t) = parameterise(a,μ,t)

f(μ,t) = x -> 1.
fμt(μ,t) = parameterise(f,μ,t)

h(μ,t) = x -> abs(cos(t/μ[3]))
hμt(μ,t) = parameterise(h,μ,t)

g(μ,t) = x -> μ[1]*exp(-x[1]/μ[2])*abs(sin(t/μ[3]))
gμt(μ,t) = parameterise(g,μ,t)

u0(μ) = x -> 0.0
u0μ(μ) = parameterise(u0,μ)

stiffness(μ,t,u,v) = ∫(aμt(μ,t)*∇(v)⋅∇(u))dΩ
mass(μ,t,uₜ,v) = ∫(v*uₜ)dΩ
rhs(μ,t,v) = ∫(fμt(μ,t)*v)dΩ + ∫(hμt(μ,t)*v)dΓn

reffe = ReferenceFE(lagrangian,Float64,order)
test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
trial = TransientTrialParamFESpace(test,gμt)

uh0μ(μ) = interpolate_everywhere(u0μ(μ),trial(μ,t0))

fesolver = ThetaMethod(LUSolver(),dt,θ)
feop = TransientLinearParamFEOperator(rhs,(stiffness,mass),ptspace,trial,test)

dir = datadir("heat_equation")

# FE quantities (snapshots)

μt_train = realisation(ptspace;nparams=20)
μ_train = get_params(μt_train)
uhμ_train = solve(fesolver,feop,μt_train,uh0μ)

μt = realisation(ptspace;nparams=1)
μ = get_params(μt)
uhμ = solve(fesolver,feop,μt,uh0μ)

times = collect(dt:dt:tf)
points = EvaluationPoints(test)

# the network maps [x;F;previous state] -> next state (temporal bundling,
# step=2 time slots per stage): both the features (forcing/BCs) and the
# reference solution are wrapped as `RolloutData` over the same clustering
features(μ) = RolloutData(FeatureBundle((aμt(μ,times),fμt(μ,times),hμt(μ,times),gμt(μ,times))),times,2)
output(uhμt) = RolloutData(uhμt,times,2)

loss_projection = RieszProjection(test,points)
loss = ProjectionLoss(test;loss_projection)

@testset "Heat equation: rollout training on a radius graph (GNO)" begin
  graph = build_graph(points;radius=1/N)
  meas = InducedMeasure(graph)
  gmodel = KernelNeuralModel(meas;hidden_layers=(16,16),activation=tanh)
  solver = RolloutNeuralSolver(gmodel;epochs=100,loss,print_every=25)

  op = neural_operator(solver,features(μ_train),output(uhμ_train),points)
  pred = solve(solver,op,features(μ),uh0μ(μ),points)

  @test pred isa NonlinearROMs.TwoStageBuckets
  @test size(pred.first_stage) == (1,NonlinearROMs.num_points(points),NonlinearROMs.num_clusters(output(uhμ)))
  @test all(isfinite,pred.first_stage)
  @test all(isfinite,pred.second_stage)
end
