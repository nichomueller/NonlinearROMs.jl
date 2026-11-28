"""
    struct IndicatorField{T} <: Field
      node::Int
      comp::Int
      nnodes::Int
    end

Member of an [`IndicatorBasis`](@ref): the field taking the value `e_comp` (the
`comp`-th unit value of type `T`) at the `node`-th of `nnodes` points, and zero at
the others. It is only defined on that list of points, identified by position:
it can be evaluated at a vector of `nnodes` points, not at a single point.
"""
struct IndicatorField{T} <: Field
  node::Int
  comp::Int
  nnodes::Int
end

function Arrays.return_cache(a::IndicatorField{T},x::AbstractVector{<:Point}) where T
  CachedArray(zeros(T,length(x)))
end

function Arrays.evaluate!(cache,a::IndicatorField{T},x::AbstractVector{<:Point}) where T
  @check length(x) == a.nnodes
  setsize!(cache,(length(x),))
  v = cache.array
  fill!(v,zero(T))
  v[a.node] = _one(T,a.comp)
  v
end

"""
    struct IndicatorBasis{T} <: AbstractVector{IndicatorField{T}}
      nnodes::Int
    end

Basis of the point values of a `T`-valued field at `nnodes` points: one
[`IndicatorField`](@ref) per (point, component), ordered point-major (column
`(node-1)*ncomp + comp`, `ncomp = num_indep_components(T)`).

Evaluated at the `nnodes` points it was built for, it returns the "identity" matrix
of size `(nnodes, nnodes*ncomp)`, whose `(k,(j-1)*ncomp+c)` entry is `e_c` if `k == j`
and zero otherwise. Points are identified by position, not by coordinates. Hence,
applying a DoF basis to it returns the matrix mapping point values to DoF values:
`σ_i(Ψ)` is a selection for nodal (Lagrangian) DoFs, and the moment weights for
moment-based DoFs (Raviart-Thomas, Nédélec). The DoF basis must be evaluated at
exactly its own nodes, which is the case for Gridap's DoF bases.
"""
struct IndicatorBasis{T} <: AbstractVector{IndicatorField{T}}
  nnodes::Int
end

IndicatorBasis(::Type{T},nnodes::Integer) where T = IndicatorBasis{T}(nnodes)

Base.size(a::IndicatorBasis{T}) where T = (a.nnodes*num_indep_components(T),)

function Base.getindex(a::IndicatorBasis{T},i::Integer) where T
  nc = num_indep_components(T)
  IndicatorField{T}(div(i-1,nc)+1,mod(i-1,nc)+1,a.nnodes)
end

function Arrays.return_cache(a::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  CachedArray(zeros(T,length(x),length(a)))
end

function Arrays.evaluate!(cache,a::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  @check length(x) == a.nnodes
  setsize!(cache,(length(x),length(a)))
  v = cache.array
  fill!(v,zero(T))
  nc = num_indep_components(T)
  for j in 1:a.nnodes, c in 1:nc
    v[j,(j-1)*nc+c] = _one(T,c)
  end
  v
end

"""
    indicator_basis(celldofs::CellDof,::Type{T}) -> CellField
    indicator_basis(V::SingleFieldFESpace) -> CellField

Cell-wise [`IndicatorBasis`](@ref) on the nodes of the DoF basis `celldofs` (or of
`get_fe_dof_basis(V)`), in the same domain as the DoF basis. Applying the DoF basis
to it returns, per cell, the matrix mapping the point values at the cell's DoF
nodes to the cell's DoF values:

    cell_mats = celldofs(indicator_basis(celldofs,T))  # (cell DoFs) × (cell nodes × components)

`T` is the value type of the fields of `V` (e.g. `VectorValue{2,Float64}`), inferred
from the FE basis when a space is given.
"""
function indicator_basis(celldofs::CellDof)
  cell_dofs = get_data(celldofs)
  T = _dof_type(testitem(cell_dofs)) 
  cell_nnodes = lazy_map(b -> length(get_nodes(b)),cell_dofs)
  cell_basis = lazy_map(n -> IndicatorBasis(T,n),cell_nnodes)
  GenericCellField(cell_basis,get_triangulation(celldofs),DomainStyle(celldofs))
end

function indicator_basis(space::FESpace)
  indicator_basis(get_fe_dof_basis(space))
end

function build_projection(space::FESpace,points::EvaluationPoints)
  ψ = indicator_basis(space)
  celldofs = get_fe_dof_basis(space)
  cellvals = lazy_map(evaluate,celldofs,ψ)
end

abstract type NeuralProjection end

Projection(args...) = @abstractmethod

struct NoProjection <: NeuralProjection end

Projection() = NoProjection()

struct LinearProjection{A<:AbstractMatrix,S} <: NeuralProjection
  matrix::A
  space::S
end

# utils 

# c-th unit value of type T
_one(::Type{T},c::Integer) where T<:Number = (@check c == 1; one(T))

function _one(::Type{T},c::Integer) where T<:MultiValue
  S = eltype(T)
  T(ntuple(k -> k == c ? one(S) : zero(S),num_indep_components(T)))
end