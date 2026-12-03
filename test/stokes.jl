using DrWatson
using Gridap
using GridapROMs
using GridapROMs.RBSteady
using Lux
using NonlinearROMs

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

features(μ) = FeatureBundle((aμ(μ),gμ(μ)))

graph = build_graph(points;radius=1/N)
meas2 = InducedMeasure(graph;coord_dims=2)
model2 = KernelNeuralModel(meas2;hidden_layers=(16,16),activation=tanh)
solver2 = NeuralSolver(model2;epochs=200,loss,print_every=50)
op2 = neural_operator(solver2,features(μ_train),uhμ_train,points)
pred2 = solve(solver2,op2,features(μ),points)
pred2_uhμ = interpolate(out_projection(μ),pred2)

input = features(μ_train)
output = uhμ_train
# data,stats = NonlinearROMs.fetch_data_and_stats(solver2,input,output,points)

# in_data = NonlinearROMs.fetch_input(solver2,input,points)
# feats = discretise(input,points)
vals = NonlinearROMs.interp(input,points)
NonlinearROMs.dataset(vals)
N = size(first(a),1)
K = size(first(a),2)
offsets = zeros(Int16,1+length(a))
@inbounds for (j,aj) in enumerate(a)
  @check size(aj,1) == N "All bundle functions must share the same number of points and parameters"
  @check size(aj,2) == K "All bundle functions must share the same number of points and parameters"
  T = eltype(aj)
  offsets[j+1] = num_indep_components(T)
end
length_to_ptrs!(offsets)
D = offsets[end]-1
data = zeros(TData,D,N,1)
@inbounds for (j,aj) in enumerate(a)
  pini = offsets[j]
  pend = offsets[j+1]-1
  for k in 1:K, i in 1:N
    aj_ik = aj[i,k]
    for (lp,p) in enumerate(pini:pend)
      data[p,i,k] = _component(aj_ik,lp)
    end
  end
end

STOP
# # NO setup

# dir = datadir("stokes")

# points = EvaluationPoints(test_p)
# loss_proj = Projection(test_p,points)
# loss = ProjectionLoss(test_p;loss_proj)

# features(μ) = FeatureBundle((aμ(μ),gμ(μ)))
# input_space(μ) = InputSpace(x,features(μ))
# output_space = OutputSpace(uhμ_train)

# # test 1: Gridap-based spaces

# fspace = FunctionSpace(test)
# fmodel = KernelNeuralModel(fspace;hidden_layers=(16,16),activation=tanh)
# solver = NeuralSolver(fmodel;epochs=200,loss=ProjectionLoss(BlockNorm((H1(),L2())),fspace),print_every=50)
# op = neural_operator(solver,input_space(μ_train),output_space)
# pred_uμ = solve(solver,op,input_space(μ))
# pred_uhμ = to_element(OutputSpace(uhμ),pred_uμ)
# visualise(dir,uhμ,pred_uhμ;variable_name="uh_gridap")

# # test 2: GNOs

# mesh_size = 1/(2*N)
# gspace = GraphInducedSpace(test;radius=mesh_size)
# gmodel = KernelNeuralModel(gspace;hidden_layers=(16,16),activation=tanh)
# solver = NeuralSolver(gmodel;epochs=200,loss=ProjectionLoss(BlockNorm((H1(),L2())),fspace),print_every=50)
# op = neural_operator(solver,input_space(μ_train),output_space)
# pred_uμ = solve(solver,op,input_space(μ))
# pred_uhμ = to_element(OutputSpace(uhμ),pred_uμ)
# visualise(dir,uhμ,pred_uhμ;variable_name="uh_gno")
