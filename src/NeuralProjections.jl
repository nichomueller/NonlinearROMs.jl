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
  offsets = _compute_offsets(get_data(x.cellpoint))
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

# projection matrix: evaluation point ids → values at space DoFs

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
      push!(I,_to_mf_dof(rows[i],mf))
      push!(J,cols[j])
      push!(V,vals[i,j])
    end
  end

  return sparse(I,J,V,m,n,(a,b)->a) # keep only one contribution
end

# evaluation matrix: space DoFs → values at evaluation points

function build_evaluation(space::FESpace,points::EvaluationPoints)
  trian = get_triangulation(space)
  basis = get_fe_basis(space)
  celldofs = get_fe_dof_basis(space)
  cellpids = _cell_to_point_ids(trian,points)
  x = lazy_map(Broadcasting(Reindex(get_points(points))),cellpids)
  cellcols = get_cell_dof_ids(space)
  cellvals = basis(CellPoint(x,trian,PhysicalDomain()))
  cellcomp = lazy_map(get_dof_to_comp,get_data(celldofs))

  cachep = array_cache(cellpids)
  cachej = array_cache(cellcols)
  cachev = array_cache(cellvals)
  cachec = array_cache(cellcomp)

  T = _dof_type(celldofs)
  nc = num_indep_components(T)
  m = num_points(points)*nc
  n = num_dofs(space)
  nf = num_free_dofs(space)

  I = Int[]
  J = Int[]
  V = TData[]
  for cell in eachindex(cellvals)
    pids = getindex!(cachep,cellpids,cell)
    cols = getindex!(cachej,cellcols,cell)
    vals = getindex!(cachev,cellvals,cell)
    comp = getindex!(cachec,cellcomp,cell)
    for ij in CartesianIndices(size(vals))
      i,j = Tuple(ij)
      c = comp[j] 
      v = _component(vals[i,j],c)
      iszero(v) && continue
      push!(I,c + (pids[i]-1)*nc)
      push!(J,_to_mf_dof(cols[j],nf))
      push!(V,v)
    end
  end
  
  return sparse(I,J,V,m,n)
end

function num_dofs(space::FESpace)
  num_free_dofs(space) + num_dirichlet_dofs(space)
end

function get_diri_values(space::FESpace)
  ndofs = num_dofs(space)
  nfdofs = num_free_dofs(space)
  dv = get_dirichlet_values(space)
  diri_vals = _diri_vals_cache(dv,ndofs)
  nfdofs == ndofs && return diri_vals
  cellids = get_cell_dof_ids(space)
  cache = array_cache(cellids)
  _get_diri_values!(diri_vals,cache,dv,cellids,nfdofs)
  diri_vals
end

# `similar(dv,TData,ndofs)` on a parametric `dv` discards the param axis (Julia's
# `similar(x,T,dims...)` with scalar `dims` just gives a plain `Vector`), which then
# makes `_get_diri_values!` dispatch to its non-parametric method and index `dv`
# (a vector *of* per-dof values across all params) as if each entry were a scalar
function _diri_vals_cache(dv,ndofs)
  similar(dv,TData,ndofs)
end

function _diri_vals_cache(dv::ConsecutiveParamVector,ndofs)
  ConsecutiveParamArray(zeros(TData,ndofs,param_length(dv)))
end

abstract type NeuralProjection <: Function end

project(a::NeuralProjection,data) = @notimplemented
interpolate(a::NeuralProjection,data) = @notimplemented

function project(a::NeuralProjection,data::AbstractData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  amat = _project(a,mat)
  reshape(amat,D,:,K)
end

function interpolate(a::NeuralProjection,data::AbstractData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  _interpolate(a,mat)
end

_project(a::NeuralProjection,x) = @abstractmethod

Projection(args...) = @abstractmethod
L2Projection(args...;kwargs...) = @abstractmethod

struct NoProjection <: NeuralProjection end

Projection() = NoProjection()

_project(::NoProjection,x) = x
_interpolate(::NoProjection,x) = x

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
    # a row-summed/"lumped" mass is only a good (positive-diagonal) approximation
    # for order-1 Lagrangian elements: higher-order shape functions are not
    # non-negative, so `∫φᵢdΩ` for an individual (vertex) one can be ~0 or
    # negative, and dividing by it blows up -- use the real mass matrix instead.
    # `_assemble_operator` only covers the `nfree` free dofs (standard FE system
    # matrix convention), same padding to `num_dofs(space)` as `get_lumped_mass`.
    M0 = TData.(RBSteady._assemble_operator(L2(),space,space))
    M = _pad_to_ndofs(M0,num_dofs(space))
  end
  P = build_projection(space,points)
  diri = get_diri_values(space)
  # `\` on a symmetric real sparse matrix dispatches through CHOLMOD, which
  # wraps it in `Hermitian` internally and does not support a sparse RHS --
  # `P` (one column per point, typically narrow) is cheap to densify instead.
  LinearProjection(space,points,M \ Matrix(P),diri)
end

function _pad_to_ndofs(M::AbstractSparseMatrix,ndofs::Integer)
  nf = size(M,1)
  nf == ndofs && return M
  I,J,V = findnz(M)
  Tv = eltype(V)
  for i in (nf+1):ndofs
    push!(I,i); push!(J,i); push!(V,one(Tv))
  end
  sparse(I,J,V,ndofs,ndofs)
end

_project(a::LinearProjection,x) = a.projection * x .+ a.dirichlet

function _interpolate(a::LinearProjection,x)
  Pxmat = a.projection * x
  # `FEFunction(a.space,Px)`'s own dirichlet values (`get_dirichlet_values(a.space)`)
  # are the space's native eltype (typically Float64), while `Px` is `TData`
  # (Float32): Gridap requires both to match, so cast rather than drop the space's
  # own (correctly-shaped, length-`num_dirichlet_dofs`) dirichlet values, which
  # `a.dirichlet` -- length-`num_dofs`, zero on the free dofs -- is not a substitute for
  dv = _astype(TData,get_dirichlet_values(a.space))
  # Gridap requires `free_values`/`dirichlet_values` to be the *same kind* of
  # container, not just the same eltype: a parametric target space gives a
  # `ConsecutiveParamVector` `dv`, so `Px` must be wrapped to match; a plain
  # (non-parametric) space gives a plain `dv`, so `Px` (always `(ndofs,K)`,
  # even for the trivial `K=1` here) must be flattened back to a plain vector.
  Px = _match_param_kind(dv,Pxmat)
  FEFunction(a.space,Px,dv)
end

_astype(::Type{T},dv::AbstractArray) where T = T.(dv)
_astype(::Type{T},dv::ConsecutiveParamVector) where T = ConsecutiveParamArray(T.(dv.data))

_match_param_kind(::ConsecutiveParamVector,Pxmat) = ConsecutiveParamArray(Pxmat)

function _match_param_kind(::AbstractVector,Pxmat)
  @check size(Pxmat,2) == 1 "A non-parametric target space can only interpolate a single sample"
  vec(Pxmat)
end

function Base.:∘(a::LinearProjection,b::LinearProjection)
  Pb2b = b.projection # ndofs_b x npoints_b
  Pb2a = build_evaluation(b.space,a.points) # npoints_a x ndofs_b
  Pa2a = a.projection # ndofs_a x npoints_a
  change_basis = Pa2a * Pb2a # ndofs_a x ndofs_b

  P = change_basis * Pb2b
  d = change_basis * b.dirichlet + a.dirichlet
  
  LinearProjection(a.space,b.points,P,d)
end

# losses

struct LossCache{A<:AbstractVector,B<:AbstractVector}
  rows::A
  cols::A
  vals::B
end

function LossCache(X::AbstractMatrix) 
  rows,cols,vals = findnz(X)
  LossCache(rows,cols,vals)
end

"""
    struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: Lux.AbstractLossFunction
      loss_proj::A 
      neural_loss_proj::B
      metadata::C
    end
"""
struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: Lux.AbstractLossFunction
  loss_proj::A
  neural_loss_proj::B
  metadata::C
end

# `LinearProjection`'s `.space`/`.points` fields (an FESpace/EvaluationPoints) are
# not things Reactant/Enzyme can trace -- but `ProjectionLoss` is itself traced on
# every training step (passed straight into `Lux.Training.single_train_step!`), so
# only the array-valued `.projection`/`.dirichlet` actually used by `_project`
# (see `project`/`unsafe_apply_loss` below) are kept; the full `LinearProjection`
# (needed for `interpolate`, after training) is kept separately by the caller.
struct TracedProjection{A,B} <: NeuralProjection
  projection::A
  dirichlet::B
end

_project(a::TracedProjection,x) = a.projection * x .+ a.dirichlet

_to_traced(a::NeuralProjection) = a
_to_traced(a::LinearProjection) = TracedProjection(a.projection,a.dirichlet)

function ProjectionLoss(loss_proj::NeuralProjection,neural_loss_proj::NeuralProjection)
  metadata = nothing
  ProjectionLoss(_to_traced(loss_proj),_to_traced(neural_loss_proj),metadata)
end

function ProjectionLoss(;
  loss_proj::NeuralProjection=Projection(),
  neural_proj::NeuralProjection=Projection(),
  kwargs...
  )

  neural_loss_proj = loss_proj ∘ neural_proj
  ProjectionLoss(loss_proj,neural_loss_proj)
end

function ProjectionLoss(
  space::FESpace;
  style=H1(),
  loss_proj::NeuralProjection=Projection(),
  neural_proj::NeuralProjection=Projection()
  )

  if isa(loss_proj,LinearProjection)
    @check space === loss_proj.space
  end
  neural_loss_proj = loss_proj ∘ neural_proj
  X = RBSteady._assemble_operator(style,space,space)
  metadata = LossCache(X)
  ProjectionLoss(_to_traced(loss_proj),_to_traced(neural_loss_proj),metadata)
end

const ProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:LossCache}

function Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)
  proj_y = project(loss.loss_proj,y)
  proj_ŷ = project(loss.neural_loss_proj,ŷ)
  Lux.unsafe_apply_loss(MSELoss(),proj_ŷ,proj_y)
end

function Lux.unsafe_apply_loss(loss::ProjectionEnergyLoss,ŷ,y)
  proj_y = project(loss.loss_proj,y)
  proj_ŷ = project(loss.neural_loss_proj,ŷ)
  proj_e = proj_ŷ .- proj_y
  @unpack rows,cols,vals = loss.metadata
  D,N,K = size(proj_e)
  sp = (1,K,N*D)
  w = reshape(vals,1,1,length(vals))
  proj_ep = reshape(permutedims(proj_e,(3,2,1)),sp)
  proj_ep′ = gather(proj_ep,cols)
  proj_normed_ep = scatter(+,proj_ep′ .* w,rows;dstsize=sp)
  return sum(proj_ep .* proj_normed_ep) / K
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
        diri_vals[_to_mf_dof(dof,nfdofs)] = dv[-dof]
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
          diri_vals.data[_to_mf_dof(dof,nfdofs),l] = dv.data[-dof,l]
        end
      end
    end
  end
end

function _cell_to_point_ids(trian::Triangulation,x::CellPoints{D}) where D
  trian_points = get_triangulation(x.cellpoint)
  if trian === trian_points
    return _table_of_offsets(get_data(x.cellpoint))
  end

  model = get_background_model(trian)
  model_points = get_background_model(trian_points)
  # do we actually need this?
  @notimplementedif model !== model_points
  @notimplementedif num_cell_dims(trian) != D

  sglue = get_glue(trian,Val(D))
  pglue = get_glue(trian_points,Val(D))
  pcoords = get_cell_coordinates(x)
  mcoords = extend(pcoords,pglue.mface_to_tface)
  scoords = lazy_map(Reindex(mcoords),sglue.tface_to_mface)
  return _table_of_offsets(scoords)
end

function _cell_to_point_ids(trian::Triangulation,x::NodalPoints)
  cell_to_pids = CellData._cell_to_pindices(x.points,trian)
  Ti = eltype(keys(cell_to_pids))
  Tv = eltype(eltype(values(cell_to_pids)))
  ptrs = zeros(Ti,1+num_cells(trian))
  for (p,v) in cell_to_pids
    ptrs[p+1] = length(v)
  end
  length_to_ptrs!(ptrs)
  data = zeros(Tv,ptrs[end]-1)
  for (p,v) in cell_to_pids
    pini = ptrs[p]
    pend = ptrs[p+1]-1
    for (k,pk) in enumerate(pini:pend)
      data[pk] = v[k]
    end
  end
  Table(data,ptrs)
end

function _compute_offsets(cellpoints)
  offsets = zeros(Int,length(cellpoints))
  offset = 0
  cache = array_cache(cellpoints)
  for cell in eachindex(cellpoints)
    cp = getindex!(cache,cellpoints,cell)
    offsets[cell] = offset
    offset += length(cp)
  end
  offsets
end

function _table_of_offsets(cellpoints)
  offsets = _compute_offsets(cellpoints)
  ndata = last(offsets) + length(last(cellpoints))
  Ti = eltype(offsets)
  ptrs = ones(Ti,1+length(offsets))
  data = Ti.(1:ndata)
  for (i,o) in enumerate(offsets)
    ptrs[i+1] += o
  end
  Table(data,ptrs)
end

_component(v::Number,c::Integer) = (@check c == 1; v)
_component(v::MultiValue,c::Integer) = v.data[c]

function _to_mf_dof(dof::Integer,nfree::Integer)
  if dof > 0
    return dof
  else
    return nfree - dof
  end
end

function get_lumped_mass(V::SingleFieldFESpace)
  dΩ = RBSteady._meas(V,V)
  d = assemble_vector(v -> ∫(v)dΩ,V)
  # `d` only covers the `nfree` free dofs (a plain `assemble_vector` on a test
  # space), but `build_projection`'s output (what this divides) has one row per
  # dof of `V`, `nfree` free + `ndirichlet` Dirichlet (`_to_mf_dof`'s convention).
  # The Dirichlet rows are never actually read downstream (Gridap's `FEFunction`
  # only indexes a `free_values` array up to `nfree`), so pad with `1` there
  # rather than leaving `M` too small to divide `P` by at all.
  dfull = ones(eltype(d),num_dofs(V))
  dfull[1:length(d)] = d
  spdiagm(dfull)
end