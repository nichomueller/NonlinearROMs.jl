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

Base.size(a::IndicatorBasis{T}) where T = (a.nnodes*num_indep_components(T),)

function Base.getindex(a::IndicatorBasis{T},i::Int) where T
  nc = num_indep_components(T)
  IndicatorField{T}(div(i-1,nc)+1,mod(i-1,nc)+1,a.nnodes)
end

function IndicatorBasis(celldofs::CellDof)
  dof = testitem(get_data(celldofs))
  nnodes = length(_dof_nodes(dof))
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
struct EvaluationPointsIds{T,A<:AbstractVector{<:Point},B<:Integer,C<:Real} <: Map
  points::A
  offset::B
  tol::C

  function EvaluationPointsIds{T}(points::A;offset::B=0,tol::C=1e-10) where {T,A,B,C}
    new{T,A,B,C}(points,offset,tol)
  end
end

function EvaluationPointsIds(x::NodalPoints,celldofs::CellDof;kwargs...)
  T = _dof_type(celldofs)
  ncells = length(get_data(celldofs))
  k = EvaluationPointsIds{T}(x.points;kwargs...)
  Fill(k,ncells)
end

function EvaluationPointsIds(x::CellPoints,celldofs::CellDof;kwargs...)
  offsets = _compute_offsets(x)
  T = _dof_type(celldofs)
  f(x,offset) = EvaluationPointsIds{T}(x;offset,kwargs...)
  lazy_map(f,get_cell_coordinates(x),offsets)
end

function num_ids(k::EvaluationPointsIds{T}) where T
  nc = num_indep_components(T)
  length(k.points)*nc
end

num_ids(k::Fill{<:EvaluationPointsIds}) = num_ids(first(k))
num_ids(k::AbstractArray{<:EvaluationPointsIds}) = sum(lazy_map(num_ids,k))

function Arrays.return_cache(k::EvaluationPointsIds{T},x::AbstractVector{<:Point}) where T
  nc = num_indep_components(T)
  CachedArray(zeros(Int32,length(x)*nc))
end

function Arrays.evaluate!(cache,k::EvaluationPointsIds{T},x::AbstractVector{<:Point}) where T
  nc = num_indep_components(T)
  setsize!(cache,(length(x)*nc,))
  r = cache.array
  fill!(r,0)
  for (i,xi) in enumerate(x)
    for (l,xl) in enumerate(k.points)
      if norm(xi-xl) ≤ k.tol
        for c in 1:nc
          r[c+(i-1)*nc] = c + (k.offset+l-1)*nc
        end
        break
      end
    end
  end
  r
end

function build_projection(space::FESpace,points::EvaluationPoints)
  celldofs = get_fe_dof_basis(space)
  projbasis = IndicatorBasis(celldofs)
  projids = EvaluationPointsIds(points,celldofs)

  xref = get_cell_dof_points(celldofs)
  xphys = change_domain(xref,PhysicalDomain())

  cellrows = get_cell_dof_ids(space)
  cellcols = lazy_map(evaluate,projids,get_data(xphys))
  cellvals = lazy_map(DofEvaluationMap(),get_data(celldofs),projbasis)
  
  cachei = array_cache(cellrows)
  cachej = array_cache(cellcols)
  cachev = array_cache(cellvals)

  m = num_dofs(space)
  mf = num_free_dofs(space)
  n = num_ids(projids)
  I = Int[]
  J = Int[]
  V = TData[]
  for cell in eachindex(cellvals)
    rows = getindex!(cachei,cellrows,cell)
    cols = getindex!(cachej,cellcols,cell)
    vals = getindex!(cachev,cellvals,cell)
    nids = (length(rows),length(cols))
    for ij in CartesianIndices(nids)
      i,j = Tuple(ij)
      (cols[j] == 0 || iszero(vals[i,j])) && continue
      push!(I,to_mf_dof(rows[i],mf))
      push!(J,cols[j])
      push!(V,vals[i,j])
    end
  end

  return sparse(I,J,V,m,n,(a,b)->a) # keep only one contribution
end

function num_dofs(space::FESpace)
  num_free_dofs(space) + num_dirichlet_dofs(space)
end

function get_diri_values(space::FESpace)
  ndofs = num_dofs(space)
  nfdofs = num_free_dofs(space)
  dv = get_dirichlet_values(space)
  diri_vals = similar(dv,TData,ndofs)
  nfdofs == ndofs && return diri_vals
  cellids = get_cell_dof_ids(space)
  cache = array_cache(cellids)
  _get_diri_values!(diri_vals,cache,dv,cellids,nfdofs)
  diri_vals
end

abstract type NeuralProjection <: Function end

interpolate(a::NeuralProjection,data) = @notimplemented

function interpolate(a::NeuralProjection,data::AbstractInputData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  amat = apply_interpolation(a,mat)
  reshape(amat,D,:,K)
end

apply_interpolation(a::NeuralProjection,x) = @abstractmethod

Projection(args...) = @abstractmethod
L2Projection(args...;kwargs...) = @abstractmethod

struct NoProjection <: NeuralProjection end

Projection() = NoProjection()

apply_interpolation(::NoProjection,x) = x

Base.:∘(a::NoProjection,b::NeuralProjection) = b
Base.:∘(a::NeuralProjection,b::NoProjection) = a

struct LinearProjection{A<:FESpace,B<:EvaluationPoints,C<:AbstractMatrix,D} <: NeuralProjection
  space::A
  points::B
  projection::C
  dirichlet::D
end

function Projection(space::FESpace,points::EvaluationPoints)
  P = build_projection(space,points)
  diri = get_diri_values(space)
  LinearProjection(space,points,P,diri)
end

function L2Projection(space::FESpace,points::EvaluationPoints;lumped=true)
  if lumped
    M = get_lumped_mass(space)
  else
    M = assemble_operator(L2(),space)
  end
  P = build_projection(space,points)
  diri = get_diri_values(space)
  LinearProjection(space,points,M \ P,diri)
end

apply_interpolation(a::LinearProjection,x) = a.projection * x + a.dirichlet

function Base.:∘(a::LinearProjection,b::LinearProjection)
  # A = ndofs_b x npoints_b 
  # B = ndofs_b x npoints_a
  # C = ndofs_a x npoints_a
  # ndofs_a x npoints_b = C * B' * A
  Pb2b = b.projection
  Pb2a = build_projection(b.space,a.points)
  Pa2a = a.projection
  change_basis = Pa2a * Pb2a'

  P = change_basis * Pb2b
  d = change_basis * b.dirichlet + a.dirichlet
  
  LinearProjection(a.space,b.points,P,d)
end

# utils

struct DofEvaluationMap <: Map end

Arrays.return_cache(::DofEvaluationMap,dofs,field) = return_cache(dofs,field)
Arrays.evaluate!(cache,::DofEvaluationMap,dofs,field) = evaluate!(cache,dofs,field)

for T in (:LinearCombinationDofVector,:MappedDofBasis)
  @eval begin
    function Arrays.return_cache(dofs::ReferenceFEs.$T,basis::IndicatorBasis)
      b = testitem(basis)
      c1 = return_cache(dofs,b)
      v = evaluate!(c1,dofs,b)
      c2 = CachedArray(similar(v,(length(v),length(basis))))
      return c1,c2
    end

    function Arrays.evaluate!(cache,dofs::ReferenceFEs.$T,basis::IndicatorBasis)
      c1,c2 = cache
      setsize!(c2,(length(dofs),length(basis)))
      r = c2.array
      for j in eachindex(basis)
        v = evaluate!(c1,dofs,basis[j])
        for i in eachindex(v)
          r[i,j] = v[i]
        end
      end
      r
    end
  end
end

function _one(::Type{T},c::Int) where T<:Number
  @check c == 1
  one(T)
end

function _one(::Type{T},c::Int) where T<:MultiValue
  S = eltype(T)
  nc = num_indep_components(T)
  T(ntuple(k -> k == c ? one(S) : zero(S),Val(nc)))
end

function _get_diri_values!(diri_vals,cache,dv,cellids,nfdofs)
  for cell in eachindex(cellids)
    dofs = getindex!(cache,cellids,cell)
    for dof in dofs
      if dof < 0
        diri_vals[to_mf_dof(dof,nfdofs)] = dv[-dof]
      end
    end
  end
end

function _get_diri_values!(
  diri_vals::ConsecutiveParamVector,
  cache,dv,cellids,nfdofs
  )

  for cell in eachindex(cellids)
    dofs = getindex!(cache,cellids,cell)
    for dof in dofs
      if dof < 0
        for l in param_eachindex(diri_vals)
          diri_vals.data[to_mf_dof(dof,nfdofs),l] = dv.data[-dof,l]
        end
      end
    end
  end
end

function to_mf_dof(dof::Int,nfree::Int)
  if dof > 0
    return dof
  else
    return nfree - dof
  end
end

function get_lumped_mass(V::SingleFieldFESpace)
  dΩ = RBSteady._meas(V,V)
  d = assemble_vector(∫(v)dΩ,V)
  spdiagm(d)
end