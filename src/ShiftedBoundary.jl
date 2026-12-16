const IN = -1 
const OUT = 1

abstract type GeoType end
struct Circle <: GeoType end
struct Flower <: GeoType end
struct Parallelogram <: GeoType end
struct Sphere <: GeoType end

struct ParamGeo{A<:GeoType} <: GeoType
  geo::A 
  inout::Int
end

ParamGeo(;geo=Circle(),inout=IN) = ParamGeo(geo,inout)

const ParamCircleGeo = ParamGeo{Circle}
const ParamFlowerGeo = ParamGeo{Flower}
const ParamParallelogramGeo = ParamGeo{Parallelogram}
const ParamSphereGeo = ParamGeo{Sphere}

function level_set(geo::GeoType)
  @abstractmethod
end

function level_set(geo::ParamCircleGeo)
  ls(μ) = x -> geo.inout*(√((x[1]-μ[1])^2 + (x[2]-μ[2])^2) - μ[3])
  lsₚ(μ) = parameterise(ls,μ)
  return lsₚ 
end

function level_set(geo::ParamFlowerGeo)
  w(μ) = x -> VectorValue(x[1]-μ[1],x[2]-μ[2])
  t(μ) = x -> angle(Complex(w(μ)(x)[1],w(μ)(x)[2]))
  R(μ) = radius*(1.0 + μ[3]*sin(μ[4]*t(μ)(x)))
  ls(μ) = x -> geo.in_out*(√(w(μ)(x)⋅w(μ)(x)) - R(μ)(x))
  lsₚ(μ) = parameterise(ls,μ)
  return lsₚ 
end

function level_set(geo::ParamParallelogramGeo)
  l₁(μ) = x -> (x[2]-μ[1][2])*(μ[2][1] - μ[1][1]) - (x[1]-μ[1][1])*(μ[2][2] - μ[1][2])
  l₂(μ) = x -> (x[2]-μ[2][2])*(μ[3][1] - μ[2][1]) - (x[1]-μ[2][1])*(μ[3][2] - μ[2][2])
  l₃(μ) = x -> (x[2]-μ[3][2])*(μ[4][1] - μ[3][1]) - (x[1]-μ[3][1])*(μ[4][2] - μ[3][2])
  l₄(μ) = x -> (x[2]-μ[4][2])*(μ[1][1] - μ[4][1]) - (x[1]-μ[4][1])*(μ[1][2] - μ[4][2])
  d₁(μ) = x -> l₁(μ)(x)/√((μ[2][1] - μ[1][1])^2 + (μ[2][2] - μ[1][2])^2)
  d₂(μ) = x -> l₂(μ)(x)/√((μ[3][1] - μ[2][1])^2 + (μ[3][2] - μ[2][2])^2)
  d₃(μ) = x -> l₃(μ)(x)/√((μ[4][1] - μ[3][1])^2 + (μ[4][2] - μ[3][2])^2)
  d₄(μ) = x -> l₄(μ)(x)/√((μ[1][1] - μ[4][1])^2 + (μ[1][2] - μ[4][2])^2)
  ls(μ) = x -> geo.in_out*minimum([d₁(μ)(x),d₂(μ)(x),d₃(μ)(x),d₄(μ)(x)])
  lsₚ(μ) = parameterise(ls,μ)
  return lsₚ 
end

function level_set(geo::ParamSphereGeo)
  ls(μ) = x -> geo.inout*(√((x[1]-μ[1])^2 + (x[2]-μ[2])^2 + (x[3]-μ[3])^2) - μ[4])
  lsₚ(μ) = parameterise(ls,μ)
  return lsₚ 
end

abstract type WeightType end
struct Binary <: WeightType end
struct Fraction <: WeightType 
  λ::Real 
end
struct Standard <: WeightType end

struct WeightStrategy{A<:WeightType,B<:GeoType} 
  weight_type::A
  geo::B
  weight_min_value::Real
  weight_quad_degree::Integer 
end

const BinaryWeight{B<:GeoType} = WeightStrategy{Binary,B}
const FractionWeight{B<:GeoType} = WeightStrategy{Fraction,B}
const StandardWeight{B<:GeoType} = WeightStrategy{Standard,B}

function WeightStrategy(;geo=CircleParams(),weight_type=Standard(),weight_min_value=0.0,weight_quad_degree=20)
  WeightStrategy(weight_type,geo,weight_min_value,weight_quad_degree)
end

function RefWeightStrategy(;kwargs...)
  weight_type = Binary()
  WeightStrategy(;weight_type,kwargs...)
end

cmpf(s::WeightStrategy) = @abstractmethod
cmpf(s::BinaryWeight) = x -> papprox(pfloat(x),1.0) 
cmpf(s::FractionWeight) = x -> pgeq(pfloat(x),1.0-s.λ)
cmpf(s::StandardWeight) = x -> pmax(x,s.weight_min_value)

function compute_weights(s::WeightStrategy,Ω::Triangulation)
  ϕₚ = level_set(s.geo)
  quad = CellQuadrature(Ω,s.weight_quad_degree)
  m0 = integrate(1.0,quad)
  cmp = cmpf(s)
  function wₚ(μ)
    i = integrate(pg(ϕₚ(μ),0.0),quad)
    i0 = lazy_map(pdiv,i,m0) 
    v = lazy_map(cmp,i0)
    CellField(v,Ω)
  end
  return wₚ
end

function distance(geo::GeoType)
  @abstractmethod
end

function shifted_distance(geo::GeoType)
  @abstractmethod
end

function distance(geo::ParamGeo)
  ϕₚ = level_set(geo)
  function distₚ(μ)
    ∇ϕ = ∇(ϕₚ(μ))
    norm_∇ϕ = pmax(pnorm(∇ϕ),1.0e-18)
    return -ϕₚ(μ)*∇ϕ/norm_∇ϕ
  end
  return distₚ
end

function shifted_distance(geo::ParamGeo)
  ϕₚ = level_set(geo)
  function shifted_distₚ(μ)
    ∇ϕ = ∇(ϕₚ(μ))
    norm_∇ϕ = pmax(pnorm(∇ϕ),1.0e-18)
    return x -> x .+ (-ϕₚ(μ)*∇ϕ/norm_∇ϕ)(x)
  end
  return shifted_distₚ
end

function shifted_function(f::Function,geo::ParamGeo)
  ϕₚ = level_set(geo)
  function shifted_f(μ)
    ϕ = ϕₚ(μ).fun(μ)
    ∇ϕ = ∇(ϕ)
    norm_∇ϕ(x) = max(norm(∇ϕ(x)),1.0e-18)
    return x -> f(x - ϕ(x)*∇(ϕ)(x)/norm_∇ϕ(x))
  end
  shifted_fₚ(μ) = parameterise(shifted_f,μ)
  return shifted_fₚ
end

function shifted_function(fₚ::AbstractParamFunction,geo::ParamGeo)
  ϕₚ = level_set(geo)
  function shifted_f(μ)
    ϕ = ϕₚ(μ).fun(μ)
    f = fₚ.fun(μ)
    ∇ϕ = ∇(ϕ)
    norm_∇ϕ(x) = max(norm(∇ϕ(x)),1.0e-18)
    return x -> f(x - ϕ(x)*∇(ϕ)(x)/norm_∇ϕ(x))
  end
  shifted_fₚ(μ) = parameterise(shifted_f,μ)
  return shifted_fₚ(_stored_args(fₚ)...)
end

function distance_field(geo::ParamGeo,Ω::Triangulation)
  dₚ = distance(geo)
  μ -> CellField(dₚ(μ),Ω)
end

function shifted_distance_field(geo::ParamGeo,Ω::Triangulation)
  sdₚ = shifted_distance(geo)
  μ -> CellField(sdₚ(μ),Ω)
end

function meanᵧ(α,v)
  γ = α.⁺/max.(α.⁺+α.⁻,1.0e-14)
  return γ*v.⁺ + (1-γ)*v.⁻
end

# transient 

struct ParameterTrajectories <: AbstractVector{Function}
  v::AbstractVector{<:Function}
end

Base.size(trajs::ParameterTrajectories) = size(trajs.v)
Base.getindex(trajs::ParameterTrajectories,i) = getindex(trajs.v,i)

(trajs::ParameterTrajectories)(μ,t) = move(trajs.v,μ,t)

function move(v::AbstractVector{<:Function},μ::Realisation,t::Real)
  @check length(v) == num_params(μ)
  μ′ = similar(μ.params)
  for (i,p) in enumerate(μ.params)
    μ′[i] = v[i](p,t)
  end
  return Realisation(μ′)
end

# operations 

pless(α::Number,β::Number) = α < β
plesseq(α::Number,β::Number) = α <= β
pg(α::Number,β::Number) = α > β
pgeq(α::Number,β::Number) = α >= β
peq(α::Number,β::Number) = α == β
pneq(α::Number,β::Number) = α != β
papprox(α::Number,β::Number) = α ≈ β
pplus(α::Number,β::Number) = α + β
pminus(α::Number,β::Number) = α - β
ptimes(α::Number,β::Number) = α * β
pdiv(α::Number,β::Number) = α / β
pmax(α::Number,β::Number) = max(α,β)
pmin(α::Number,β::Number) = min(α,β)

for op in (:pless,:plesseq,:pg,:pgeq,:peq,:pneq,:papprox,:pplus,:pminus,:ptimes,:pdiv,:pmax,:pmin)
  @eval begin
    function ($op)(A::GenericParamBlock,α::Number)
      GenericParamBlock([$op(A.data[i],α) for i in eachindex(A.data)])
    end

    function ($op)(α::Number,A::GenericParamBlock)
      GenericParamBlock([$op(α,A.data[i]) for i in eachindex(A.data)])
    end

    function ($op)(A::TrivialParamBlock,α::Number)
      TrivialParamBlock([$op(A.data,α),A.plength])
    end

    function ($op)(α::Number,A::TrivialParamBlock)
      TrivialParamBlock([$op(α,A.data),A.plength])
    end

    function ($op)(f::ParamFunction,α::Number)
      _fun(μ) = x -> $op(f.fun(μ)(x),α)
      ParamFunction(_fun,f.params)
    end

    function ($op)(α::Number,f::ParamFunction)
      _fun(μ) = x -> $op(α,f.fun(μ)(x))
      ParamFunction(_fun,f.params)
    end

    function ($op)(f::TransientParamFunction,α::Number)
      _fun(μ,t) = x -> $op(f.fun(μ,t)(x),α)
      TransientParamFunction(_fun,f.params,f.times)
    end

    function ($op)(α::Number,f::TransientParamFunction)
      _fun(μ,t) = x -> $op(α,f.fun(μ,t)(x))
      TransientParamFunction(_fun,f.params,f.times)
    end
  end
end

pnorm(x::Union{Number,AbstractArray{<:Number}}) = norm(x)

function pnorm(A::GenericParamBlock)
  GenericParamBlock([pnorm(A.data[i]) for i in eachindex(A.data)])
end

function pnorm(A::TrivialParamBlock)
  TrivialParamBlock([pnorm(A.data),A.plength])
end

function pnorm(f::ParamFunction)
  _fun(μ) = x -> pnorm(f.fun(μ)(x))
  ParamFunction(_fun,f.params)
end

function pnorm(f::TransientParamFunction)
  _fun(μ,t) = x -> pnorm(f.fun(μ,t)(x))
  TransientParamFunction(_fun,f.params,f.times)
end

pfloat(A::GenericParamBlock) = GenericParamBlock(float.(A.data))
pfloat(A::TrivialParamBlock) = TrivialParamBlock(float(A.data),A.plength)

# SBM space

struct SBMFESpace{A<:FESpace,B} <: SingleFieldFESpace
  space::A
  α::B
end

FESpaces.ConstraintStyle(::Type{<:SBMFESpace{A}}) where A = ConstraintStyle(A)
FESpaces.get_free_dof_ids(f::SBMFESpace) = get_free_dof_ids(f.space)
FESpaces.get_vector_type(f::SBMFESpace) = get_vector_type(f.space)
CellData.get_triangulation(f::SBMFESpace) = get_triangulation(f.space)
FESpaces.get_cell_dof_ids(f::SBMFESpace) = get_cell_dof_ids(f.space)
FESpaces.get_fe_basis(f::SBMFESpace) = get_fe_basis(f.space)
FESpaces.get_fe_dof_basis(f::SBMFESpace) = get_fe_dof_basis(f.space)
FESpaces.get_cell_constraints(f::SBMFESpace) = get_cell_constraints(f.space)
FESpaces.get_cell_isconstrained(f::SBMFESpace) = get_cell_isconstrained(f.space)
FESpaces.get_dirichlet_dof_ids(f::SBMFESpace) = get_dirichlet_dof_ids(f.space)
FESpaces.num_dirichlet_tags(f::SBMFESpace) = num_dirichlet_tags(f.space)
FESpaces.get_dirichlet_dof_tag(f::SBMFESpace) = get_dirichlet_dof_tag(f.space)
FESpaces.get_dof_value_type(f::SBMFESpace) = get_dof_value_type(f.space)
FESpaces.get_dirichlet_dof_values(f::SBMFESpace) = get_dirichlet_dof_values(f.space)
FESpaces.get_fe_space(f::SBMFESpace) = get_fe_space(f.space)

function FESpaces.scatter_free_and_dirichlet_values(
  f::SBMFESpace,
  free_values,
  dirichlet_values
  )

  scatter_free_and_dirichlet_values(f.space,free_values,dirichlet_values)
end

function FESpaces.gather_free_and_dirichlet_values!(
  free_values,
  dirichlet_values,
  f::SBMFESpace,
  cell_vals
  )

  gather_free_and_dirichlet_values!(free_values,dirichlet_values,f.space,cell_vals)
end

function Arrays.evaluate(f::SBMFESpace,args...)
  SBMFESpace(evaluate(f.space,args...),f.α(args...))
end

(f::SBMFESpace)(args...) = evaluate(f,args...)

# compat 

function CellData.CellField(f::AbstractArray{<:ParamBlock},trian::Triangulation,domain_style::DomainStyle)
  @check length(f)==num_cells(trian)  """\n
  You are trying to build a CellField from an array of length $(length(f))
  on a Triangulation with $(num_cells(trian)) cells. The length of the given array
  and the number of cells should match.
  """
  cell_field = lazy_map(constant_field,f)
  GenericCellField(cell_field,trian,domain_style)
end

# utils 

_stored_args(fₚ::ParamFunction) = (get_params(fₚ),)
_stored_args(fₚ::TransientParamFunction) = (get_params(fₚ),get_times(fₚ))