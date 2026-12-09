using GridapROMs 
using GridapROMs.RBSteady
using Gridap
using LinearAlgebra
using NonlinearROMs

# x-coordinate of the center ∈ (0.35,0.65)
# y-coordinate of the center ∈ (0.35,0.65)
# radius ∈ (0.1,0.25)
pdomain = (0.35,0.65,0.35,0.65,0.1,0.25)
pspace = ParamSpace(pdomain)

domain = (0.0,1.0,0.0,1.0)
n_cells = (10,10)
model = CartesianDiscreteModel(domain,n_cells)
Ω = Interior(model)
Λ = Skeleton(Ω)
labels = get_face_labeling(model)
add_tag_from_tags!(labels,"diri0",[1,2,3,4,5,6,7])
add_tag_from_tags!(labels,"outlet",[8])

geo = ParamGeo(;geo=Circle(),inout=OUT)
weight_min_value = 0.0
weight_quad_degree = 20
strategy = WeightStrategy(;weight_type=Standard(),geo,weight_min_value,weight_quad_degree)

# u = 0 on outer walls (Dirichlet, enforced strongly)
# u = 1 on immersed circle (Dirichlet, enforced via GSBM/Nitsche)
# ∂u/∂n = 0 on outlet (natural Neumann)
u₀(μ) = x -> 0.0
u₀ₚ(μ) = parameterise(u₀,μ)
uB(μ) = x -> 1.0
uBₚ(μ) = parameterise(uB,μ)

order = 2
D = num_dims(Ω)
reffe = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(Ω,reffe,conformity=:H1,dirichlet_tags="diri0")
U = ParamTrialFESpace(V,u₀ₚ)

# Define measures
degree = 2*order
dΩ = Measure(Ω,degree)
dΛ = Measure(Λ,degree)
nΛ = get_normal_vector(Λ)

# Auxiliar variables
cellmeas = get_cell_measure(Ω)
h = mean(CellField(lazy_map(vol->(vol)^(1/D),cellmeas),Ω))
h3 = mean(CellField(lazy_map(vol->((vol)^(1/D))^3,cellmeas),Ω))
α = compute_weights(strategy,Ω)
αₚ(μ) = 1.0 * (mean(α(μ)) .> 0.0) * (mean(α(μ)) .< 1.0) * (abs(jump(α(μ))) .< 1.0)
αₑ(μ) = 1.0 * (mean(α(μ)) .== 0.0)

dcf(μ) = CellField(distance(geo)(μ),Ω)
udₚ(μ) = CellField(shifted_function(uBₚ(μ),geo),Ω)

function sᵤ(μ,u)
  dcfₚ = dcf(μ)
  u + dcfₚ⋅∇(u) + 1/2*(dcfₚ⋅(dcfₚ⋅∇∇(u)))
end
sᵤ¹(μ,u) = u + dcf(μ)⋅∇(u)

# Define variational problem
f(x) = 0.0   # source term (Laplace problem)

β₁ = 20.0
βᵤ = 1.0
η = 1.0
γ = β₁*(order+1)^2*η  # Nitsche penalty

function a(μ,u,v)
  αp = α(μ)
  αpₛ = αₚ(μ)+αₑ(μ)
  mᵧ = meanᵧ(αp,sᵤ(μ,u))
  (
    ∫( αp*(∇(u)⋅∇(v)) )dΩ -
    ∫( meanᵧ(αp,∇(u))⋅jump(αp*nΛ*v) )dΛ -
    ∫( (meanᵧ(αp,∇(v))⋅jump(αp*nΛ))*mᵧ )dΛ +
    ∫( (γ/h*abs(jump(αp)))*(meanᵧ(αp,sᵤ¹(μ,v)))*mᵧ )dΛ +
    ∫( βᵤ*αpₛ*( h*(jump(nΛ⋅∇(u))*jump(nΛ⋅∇(v))) +
    h3*(jump((nΛ⋅∇∇(u))⋅nΛ)*jump((nΛ⋅∇∇(v))⋅nΛ)) ) )dΛ
  )
end

function l(μ,v)
  αp = α(μ)
  ud = udₚ(μ)
  (
    ∫( αp*f*v )dΩ -
    ∫( (meanᵧ(αp,∇(v))⋅jump(αp*nΛ))*ud )dΛ +
    ∫( (γ/h*abs(jump(αp)))*meanᵧ(αp,sᵤ¹(μ,v)*ud) )dΛ
  )
end

op = LinearParamFEOperator(l,a,pspace,U,V)
fesolver = LinearFESolver(LUSolver())

μ_train = realisation(pspace,nparams=100)
uh_train = solve(fesolver,op,μ_train)
features_train = FeatureBundle((α(μ_train),sᵤ(μ_train,uh_train)))

μ = realisation(pspace,nparams=10,sampling=:uniform)
uh = solve(fesolver,op,μ)
features = FeatureBundle((α(μ),sᵤ(μ,uh)))

# procedure: 
# 1) select a set of nodes on which the features are evaluated 
# 2) define a projection to an integration space 
# 3) define a measure on the integration space
# 4) define a projection to a loss space 
# 5) define a projection to U(μ)

# 1)

reffe_eval = ReferenceFE(lagrangian,Float64,order-1)
space_eval = TestFESpace(Ω,reffe_eval,conformity=:L2)
points = EvaluationPoints(space_eval)

# 2)

space_int = space_eval
proj_int = Projection(space_int,points)

# 3)

meas = InducedMeasure(proj_int)

# 4) here we define an AgFEM space which represents a "base configuration" for the 
# evaluation of the loss. A good compromise is the circular hole with center and radius
# at the midpoint of the parameter space

using GridapEmbedded

R = (0.1+0.25) / 2
x0 = Point((0.35+0.65)/2,(0.35+0.65)/2)
cutgeo = cut(model,!disk(R,x0=x0))

Ωact = Triangulation(cutgeo,ACTIVE)
Ωphys = Triangulation(cutgeo,PHYSICAL)
Γemb = EmbeddedBoundary(cutgeo)

dΓemb = Measure(Γemb,degree)

strategy = AggregateAllCutCells()
aggregates = aggregate(strategy,cutgeo)

loss_testact = TestFESpace(Ωact,reffe,conformity=:H1,dirichlet_tags="diri0")
loss_test = AgFEMSpace(loss_testact,aggregates)
loss_trial = ParamTrialFESpace(loss_test,u₀ₚ)

hmax = maximum(lazy_map(maximum,h(get_cell_points(Ωact))))
loss_style = NitscheH1(Γemb,γ,hmax)

proj_loss = Projection(loss_trial(μ_train),points)
proj_loss_from_int = proj_loss ∘ proj_int
loss = ProjectionLoss(proj_loss,proj_loss_from_int,loss_trial;style=loss_style)

# 5) 

out_projection = Projection(U(μ),points)

# neural operator workflow

model = KernelNeuralModel(meas;hidden_layers=(16,16),activation=tanh)
solver = NeuralSolver(model;epochs=200,loss,print_every=50)
op = neural_operator(solver,features_train,uh_train,points)
pred = solve(solver,op,features,points)

pred_uhμ = interpolate(out_projection,pred)
visualise(dir,uhμ,pred_uhμ;variable_name="uh_gno")

##
using Gridap.FESpaces

data,stats = NonlinearROMs.fetch_data_and_stats(solver,features_train,uh_train,points)
NO = NonlinearROMs.build_model(solver,data)
(in,out) = data

using Random
using Lux
rng = Random.default_rng()
ps = Lux.initialparameters(rng,NO)
st = Lux.initialstates(rng,NO)
int_output = NO(in,ps,st)

ly = NO.layers.layer_2.kernel
x = in
xk = NonlinearROMs.gather_data(x,ly.measure)
# meas = ly.measure
# gr = meas.measure
# v′ = permutedims(NonlinearROMs._to_dofs(meas,x),(1,3,2))
# src′ = NNlib.gather(v′,NonlinearROMs.get_src_ids(gr))
# dst′ = NNlib.gather(v′,NonlinearROMs.get_dst_ids(gr))
# out′ = NonlinearROMs.combine_message(NonlinearROMs.get_message_rule(gr),src′,dst′)
# permutedims(out′,(1,3,2))
ps = Lux.initialparameters(rng,ly.kernel)
st = Lux.initialstates(rng,ly.kernel)
k,st = evaluate(ly.kernel,xk,ps,st)
y = kv(k,v,ly.measure)
z = integration(y,ly.measure)