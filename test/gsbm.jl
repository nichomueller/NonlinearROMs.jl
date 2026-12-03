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
reffeᵤ = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(Ω,reffeᵤ,conformity=:H1,dirichlet_tags=["diri0"])
U = ParamTrialFESpace(V,[u₀ₚ])

# Define measures
dΩ = Measure(Ω,2*order)
dΛ = Measure(Λ,2*order)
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

op = LinearParamOperator(l,a,pspace,U,V)