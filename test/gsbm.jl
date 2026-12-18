using DrWatson
using GridapROMs 
using GridapROMs.RBSteady
using Gridap
using LinearAlgebra
using NonlinearROMs

# x-coordinate of the center ∈ (0.1,0.9)
# y-coordinate of the center ∈ (0.1,0.9)
# radius ∈ (0.1,0.3)
pdomain = (0.1,0.9,0.1,0.9,0.1,0.3)
pspace = ParamSpace(pdomain)

domain = (0.0,1.0,0.0,1.0)
n_cells = (50,50)
model = CartesianDiscreteModel(domain,n_cells)
Ω = Interior(model)
Λ = Skeleton(Ω)
labels = get_face_labeling(model)
add_tag_from_tags!(labels,"walls",[1,2,3,4,5,6,7])
add_tag_from_tags!(labels,"outlet",[8])
Γ = Boundary(Ω,tags="boundary")
Γw = Boundary(Ω,tags="walls")

geo = ParamGeo(;geo=Circle(),inout=OUT)
weight_min_value = 0.0
weight_quad_degree = 20
strategy = WeightStrategy(;weight_type=Standard(),geo,weight_min_value,weight_quad_degree)

uB(μ) = x -> 1.0
uBₚ(μ) = parameterise(uB,μ)

order = 2
D = num_dims(Ω)
reffe = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(Ω,reffe,conformity=:H1)
U = ParamTrialFESpace(V)

# Define measures
degree = 2*order
dΩ = Measure(Ω,degree)
dΛ = Measure(Λ,degree)
dΓ = Measure(Γ,degree)
dΓw = Measure(Γw,degree)
nΛ = get_normal_vector(Λ)
nΓ = get_normal_vector(Γ)
nΓw = get_normal_vector(Γw)

# Auxiliar variables
cellmeas = get_cell_measure(Ω)
hc = CellField(lazy_map(vol->(vol)^(1/D),cellmeas),Ω) # cell-wise, for boundary terms
h = mean(hc)
h3 = mean(CellField(lazy_map(vol->((vol)^(1/D))^3,cellmeas),Ω))
α = compute_weights(strategy,Ω)
αₚ(μ) = 1.0 * (mean(α(μ)) .> 0.0) * (mean(α(μ)) .< 1.0) * (abs(jump(α(μ))) .< 1.0)
αₑ(μ) = 1.0 * (mean(α(μ)) .== 0.0)
αcut(μ) = 1.0 * (0.0 .< α(μ) .< 1.0) # cut cells: shifted Dirichlet on Γ
αwall(μ) = 1.0 * (α(μ) .== 1.0)      # uncut cells: Nitsche u = 0 on the walls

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
    h3*((nΛ.⁺⋅jump(nΛ⋅∇∇(u)))⋅(nΛ.⁺⋅jump(nΛ⋅∇∇(v)))) ) )dΛ +
    ∫( αcut(μ)*( -(∇(u)⋅(αp*v*nΓ)) - (∇(v)⋅(αp*nΓ))*sᵤ(μ,u) + (γ/hc*αp)*(sᵤ¹(μ,v)*sᵤ(μ,u)) ) )dΓ +
    ∫( αwall(μ)*( -(∇(u)⋅nΓw)*v - (∇(v)⋅nΓw)*u + (γ/hc)*(u*v) ) )dΓw
  )
end

function l(μ,v)
  αp = α(μ)
  ud = udₚ(μ)
  (
    ∫( αp*f*v )dΩ -
    ∫( (meanᵧ(αp,∇(v))⋅jump(αp*nΛ))*ud )dΛ +
    ∫( (γ/h*abs(jump(αp)))*meanᵧ(αp,sᵤ¹(μ,v)*ud) )dΛ +
    ∫( αcut(μ)*( -(∇(v)⋅(αp*nΓ))*ud + (γ/hc*αp)*(sᵤ¹(μ,v)*ud) ) )dΓ
    # walls: u = 0, so no rhs contribution; outlet: ∂u/∂n = 0
  )
end

op = LinearParamFEOperator(l,a,pspace,U,V)
fesolver = LinearFESolver(LUSolver())
features(μ) = FeatureBundle((α(μ),dcf(μ),udₚ(μ)))

μ_train = realisation(pspace,nparams=100)
uh_train = solve(fesolver,op,μ_train)

μ = realisation(pspace,nparams=10,sampling=:uniform)
uh = solve(fesolver,op,μ)

# procedure: 
# 1) select a set of nodes on which the features are evaluated 
# 2) define a projection to an integration space 
# 3) define a measure on the integration space
# 4) define a projection to a loss space 
# 5) define a projection to U(μ)

# 1)

# the features are evaluated at the nodes of an order-2 DG space. These contain the
# nodes of every order-2 space (loss space, U(μ), V), so the projected point values
# can reproduce uh exactly: with order-1 points P·y is only the P1 interpolant of uh,
# and the residual of `op` at the targets is ~1e5 instead of ~1e-7
reffe_eval = ReferenceFE(lagrangian,Float64,order)
space_eval = TestFESpace(Ω,reffe_eval,conformity=:L2)
trial_eval = ParamTrialFESpace(space_eval)
points = EvaluationPoints(space_eval)

# 2)

space_int = space_eval
proj_int = Projection(space_int,points)

# 3)

meas = InducedMeasure(proj_int)

# 4) the loss is measured in the α(μ)-weighted H1 norm on the background space, i.e.
# on the physical domain of each sample. With weakly imposed BCs, V has no Dirichlet
# DoFs, so it is the loss space for every μ. α is read from the inputs of each batch
# (feature 1 of `features`), so the batches can be shuffled

# the targets, sampled at `points`, are projected like the predictions: the loss
# vanishes when the network reproduces the point values

space_loss = SBMFESpace(trial_eval(μ_train),α(μ_train))
proj_loss = Projection(space_loss,points)
loss = ProjectionLoss(proj_loss,proj_loss,space_loss;style=H1())

# 5) 

out_projection = Projection(U(μ),EvaluationPoints(V)) ∘ proj_int

# neural operator workflow

model = KernelNeuralModel(meas;hidden_layers=(16,16),activation=tanh)
solver = NeuralSolver(model;epochs=1000,loss,print_every=50)
nop = neural_operator(solver,features(μ_train),uh_train,points)
pred = solve(solver,nop,features(μ),points)

pred_uh = NonlinearROMs.interpolate(out_projection,pred)
dir = datadir("gsbm")
visualise(dir,uh,pred_uh;variable_name="uh_dg_(16,16)")

# use a graph measure

graph = build_graph(points;radius=0.3)
gmeas = InducedMeasure(graph)
gmodel = KernelNeuralModel(gmeas;hidden_layers=(16,16),activation=tanh)
gsolver = NeuralSolver(gmodel;epochs=1000,loss,print_every=50)
gnop = neural_operator(gsolver,features(μ_train),uh_train,points)
gpred = solve(gsolver,gnop,features(μ),points)

gpred_uh = NonlinearROMs.interpolate(out_projection,gpred)
visualise(dir,uh,gpred_uh;variable_name="uh_gno_(16,16)")

# now use the physics-informed loss: the data loss above, plus the residual of `op`
# (all its BCs are weak, so V has no Dirichlet DoFs) in the dual H1 norm of V. The
# prediction reaches V through the integration space, as in the data loss

pispace_loss = V
piproj_loss = Projection(pispace_loss,EvaluationPoints(V)) ∘ proj_int

# the residuals are stored per training sample: μ must be the training parameters
piloss = PhysicsInformedLoss(op,loss,μ_train,piproj_loss;λ=0.1/γ)
pigsolver = NeuralSolver(gmodel;epochs=1000,loss=piloss,print_every=50,name="PI-GNO")
pignop = neural_operator(pigsolver,features(μ_train),uh_train,points)
pigpred = solve(pigsolver,pignop,features(μ),points)

pigpred_uh = NonlinearROMs.interpolate(out_projection,pigpred)
visualise(dir,uh,pigpred_uh;variable_name="uh_pigno_(16,16)")
