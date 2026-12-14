# # Tutorial: a Neural Operator surrogate for parametric Stokes flow
#
# This is a short companion to the
# [Poisson tutorial](@ref "Tutorial: a Neural Operator surrogate for a parametric Poisson problem"),
# which it assumes you have read: the parameter space, `ParamFunction`/
# `parameterise`, `EvaluationPoints`/`discretise`, `KernelNeuralModel`, and the
# `InducedMeasure`s are all unchanged here. This tutorial only calls out what is genuinely different
# about a **multi-field, vector-valued** problem: Taylor-Hood Stokes.
# ```math
# -\nabla\cdot(a(\mu)\nabla u) + \nabla p = 0, \qquad \nabla\cdot u = 0
# \ \text{in } \Omega, \qquad u = g(\mu) \ \text{on } \Gamma_D.
# ```
# `u` (velocity, quadratic) and `p` (pressure, linear) are the two fields; the
# parameter ``\mu\in\mathbb R^3`` controls the viscosity-like coefficient
# `a(μ)` and the inflow profile `g(μ)`.

using DrWatson
using Gridap
using GridapROMs
using GridapROMs.RBSteady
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

# ## 1. A `MultiFieldFESpace` weak form
#
# Nothing here is specific to `NonlinearROMs.jl`: `test`/`trial` are built the
# usual Gridap way, as a Taylor-Hood pair (quadratic velocity, linear
# pressure) sharing one triangulation, and `stiffness`/`rhs` are the standard
# saddle-point weak form -- `⊙` is a full (Frobenius) tensor contraction,
# needed because `∇(v)` of a *vector-valued* trial function is a 2nd-order
# tensor, unlike the scalar Poisson case's `⋅`.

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

μ_train = realisation(pspace;nparams=50)
uhμ_train = solve(fesolver,feop,μ_train)

μ = realisation(pspace;nparams=1)
uhμ = solve(fesolver,feop,μ)

# ## 2. Evaluation points for a multi-field problem
#
# The network predicts the three channels ``(u_1,u_2,p)`` at every evaluation
# point, so the points must carry the DoFs of *both* fields. For Taylor-Hood,
# the nodes of the (quadratic) velocity space contain those of the (linear)
# pressure space: for one element, velocity (Q2) has a DoF at every corner,
# edge-midpoint and centre node, pressure (Q1) only at the 4 corners.
#
# ![DOF layout for a Taylor-Hood element](assets/stokes/dof_layout.svg)
#
# The points are therefore the nodes of a *scalar* Q2 space on the same mesh
# (taking those of `test_u` would list every node once per velocity component).
# [`discretise`](@ref) samples the multi-field solution there as a `(3,N,K)`
# array, the fields stacked channel-wise, and the multi-field
# [`Projection`](@ref) onto `trial(μ)` maps each field's channels back to its
# own DoFs: the velocity from every node, the pressure from the corners only.

dir = datadir("stokes")

points = EvaluationPoints(TestFESpace(Ω,ReferenceFE(lagrangian,Float64,order);conformity=:H1))
features(μ) = FeatureBundle((aμ(μ),gμ(μ)))
out_projection = Projection(trial(μ),points)

# ## 3. The training loss
#
# The [`ProjectionLoss`](@ref)es of the Poisson tutorial are defined for a
# single-field space only, so this tutorial trains on the default ``\ell^2`` loss
# of the point values.
#
# ## 4. A GNO surrogate
#
# Everything downstream -- `KernelNeuralModel`, `NeuralSolver`,
# `neural_operator`, `solve`, `interpolate`, `visualise` -- is the same call
# pattern as in the Poisson tutorial.

mesh_size = 1/(2*N)
graph = build_graph(points;radius=2.4*mesh_size)
gmodel = KernelNeuralModel(InducedMeasure(graph);hidden_layers=(16,16),activation=tanh)
solver = NeuralSolver(gmodel;epochs=200,print_every=50)
op = neural_operator(solver,features(μ_train),uhμ_train,points)
pred_uμ = solve(solver,op,features(μ),points)
pred_uhμ = interpolate(out_projection,pred_uμ)
visualise(dir,uhμ,pred_uhμ;variable_name="uh_gno")

# `visualise` writes velocity and pressure as separate `CellField`s into the
# same `.vtu` (see [`visualise`](@ref)'s `MultiFieldFEFunction` handling), so
# `datadir("stokes")/plot/uh_gno.vtu` opens in ParaView with both fields'
# true/predicted/error triplets at once. Note that `hidden_layers=(16,16)` is a
# single non-local layer, so with this small a network/epoch budget expect a
# rough surrogate.
