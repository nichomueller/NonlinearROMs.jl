struct IndicatorField{T} <: Field
  node::Int
  comp::Int
  nnodes::Int
end

function Arrays.return_cache(::IndicatorField{T},x::AbstractVector{<:Point}) where T
  CachedArray(zeros(T,length(x)))
end

function Arrays.evaluate!(cache,f::IndicatorField{T},x::AbstractVector{<:Point}) where T
  @check length(x) == f.nnodes
  setsize!(cache,(length(x),))
  v = cache.array
  fill!(v,zero(T))
  v[f.node] = _one(T,f.comp)
  v
end

struct IndicatorBasis{T} <: AbstractVector{IndicatorField{T}} 
  nnodes::Int
end

Base.length(a::IndicatorBasis{T}) where T = a.nnodes*num_indep_components(T)

function Base.getindex(a::IndicatorBasis{T},i::Int) where T
  nc = num_indep_components(T)
  IndicatorField{T}(div(i-1,nc)+1,mod(i-1,nc)+1,a.nnodes)
end

function IndicatorBasis(celldofs::CellDof)
  dof = testitem(get_data(celldofs))
  nnodes = length(get_nodes(dof))
  ncells = length(get_data(celldofs))
  T = _dof_type(dof)
  Fill(IndicatorBasis{T}(nnodes),ncells)
end

function Arrays.return_cache(::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  nc = num_indep_components(T)
  CachedArray(zeros(T,length(x),length(x)*nc))
end

function Arrays.evaluate!(cache,::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  nc = num_indep_components(T)
  setsize!(cache,(length(x),length(x)*nc))
  r = cache.array
  fill!(r,zero(T)) 
  for i in eachindex(x), c in 1:nc
    r[i,(i-1)*nc+c] = _one(T,c)
  end
  r
end

# fetches the column ids 
struct EvaluationPointsIds{T,A<:EvaluationPoints,M} <: Map
  points::A
  searchmethod::M
  
  function EvaluationPointsIds{T}(
    points::A;
    tol=1e-10,
    searchmethod::M=KDTreeSearch(;tol=tol)
    ) where {T,A,M}

    new{T,A,M}(points,searchmethod)
  end
end

function Arrays.return_cache(k::EvaluationPointsIds,x::AbstractVector{<:Point})
  CachedArray(zeros(Int,length(x)))
end

function Arrays.evaluate!(cache,k::EvaluationPointsIds,x::AbstractVector{<:Point})
  p = k.points
  setsize!(cache,(length(x),))
  r = cache.array
  fill!(r,0)
  for (i,xi) in enumerate(x)
    for (l,xl) in enumerate(p.points)
      if norm(xi-xl) ≤ k.tol
        r[i] = l#1 + (l-1)*nc
        break
      end
    end
  end
  r
end

function build_projector(space::FESpace,points::EvaluationPoints)
  celldofs = get_fe_dof_basis(space)
  projbasis = IndicatorBasis(celldofs)
  projids = EvaluationPointsIds(points)

  xref = get_cell_dof_points(celldofs)
  xphys = change_domain(xref,PhysicalDomain())

  cellvals = lazy_map(evaluate,get_data(celldofs),projbasis)
  cellids  = lazy_map(projids,get_data(xphys))
  # to be continued
end

# utils

function _one(::Type{T},c::Int) where T<:Number
  @check c == 1
  one(T)
end

function _one(::Type{T},c::Int) where T<:MultiValue
  S = eltype(T)
  nc = num_indep_components(T)
  T(ntuple(k -> k == c ? one(S) : zero(S),Val(nc)))
end
