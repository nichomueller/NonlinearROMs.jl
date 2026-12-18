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

# fetches the column ids: matches the dof nodes of a cell against the candidate
# evaluation points `points[ids]`, returning the global (point,component) ids
struct EvaluationPointsIds{T,A<:AbstractVector{<:Point},B<:AbstractVector{<:Integer},C<:Real} <: Map
  points::A
  ids::B
  tol::C

  function EvaluationPointsIds{T}(points::A,ids::B=Base.OneTo(length(points));tol::C=1e-10) where {T,A,B,C}
    new{T,A,B,C}(points,ids,tol)
  end
end

function EvaluationPointsIds(trian::Triangulation,x::NodalPoints,celldofs::CellDof;kwargs...)
  T = _dof_type(celldofs)
  k = EvaluationPointsIds{T}(x.points;kwargs...)
  Fill(k,num_cells(trian))
end

function EvaluationPointsIds(trian::Triangulation,x::CellPoints,celldofs::CellDof;kwargs...)
  T = _dof_type(celldofs)
  points = get_points(x)
  cellpids = _cell_to_point_ids(trian,x)
  lazy_map(ids -> EvaluationPointsIds{T}(points,ids;kwargs...),cellpids)
end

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
    for l in k.ids
      if norm(xi-k.points[l]) ≤ k.tol
        for c in 1:nc
          r[c+(i-1)*nc] = c + (l-1)*nc
        end
        break
      end
    end
  end
  r
end

# projection matrix: evaluation point ids → values at space DoFs

function build_projection(space::FESpace,points::EvaluationPoints)
  T = eltype2(get_vector_type(space))
  trian = get_triangulation(space)
  celldofs = get_fe_dof_basis(space)
  projbasis = IndicatorBasis(celldofs)
  projids = EvaluationPointsIds(trian,points,celldofs)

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
  n = num_points(points)*num_indep_components(_dof_type(celldofs))
  # a dof shared by several cells is evaluated by each of them; its row is taken from
  # the first cell only
  owner = zeros(Int,m)
  I = Int[]
  J = Int[]
  V = T[]
  for cell in eachindex(cellvals)
    rows = getindex!(cachei,cellrows,cell)
    cols = getindex!(cachej,cellcols,cell)
    vals = getindex!(cachev,cellvals,cell)
    for (i,row) in enumerate(rows)
      dof = _to_mf_dof(row,mf)
      iszero(owner[dof]) && (owner[dof] = cell)
      owner[dof] == cell || continue
      for (j,col) in enumerate(cols)
        (col == 0 || iszero(vals[i,j])) && continue
        push!(I,dof)
        push!(J,col)
        push!(V,vals[i,j])
      end
    end
  end

  # a dof whose node is not among the points would be set to zero; check that this does not happen
  nempty = m - length(unique(I))
  @check iszero(nempty) "$nempty of the $m DoFs of the space have no evaluation point: the points must contain the dof nodes of the space"

  return sparse(I,J,V,m,n)
end

function build_projection(space::FESpaceWithLinearConstraints,points::EvaluationPoints)
  T = eltype2(get_vector_type(space))
  P = build_projection(space.space,points)
  mDOF_to_DOF = space.mDOF_to_DOF
  n_mDOFs = length(mDOF_to_DOF)
  n_DOFs = num_dofs(space.space)
  @check n_mDOFs == num_dofs(space)
  I = collect(1:n_mDOFs)
  J = collect(mDOF_to_DOF)
  V = ones(T,n_mDOFs)
  restriction = sparse(I,J,V,n_mDOFs,n_DOFs)
  restriction * P
end

function build_projection(space::AbstractTrialFESpace,points::EvaluationPoints)
  build_projection(get_fe_space(space),points)
end

# evaluation matrix: space DoFs → values at evaluation points

function build_evaluation(space::FESpace,points::EvaluationPoints)
  T = eltype2(get_vector_type(space))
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

  nc = _num_comps(celldofs)
  m = num_points(points)*nc
  n = num_dofs(space)
  nf = num_free_dofs(space)

  I = Int[]
  J = Int[]
  V = T[]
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

function build_evaluation(space::FESpaceWithLinearConstraints,points::EvaluationPoints)
  E = build_evaluation(space.space,points)
  DOF_to_mDOFs = space.DOF_to_mDOFs
  DOF_to_coeffs = space.DOF_to_coeffs
  n_DOFs = length(DOF_to_mDOFs)
  n_mDOFs = length(space.mDOF_to_DOF)
  I = similar(DOF_to_mDOFs.data,Int)
  for DOF in 1:n_DOFs
    for q in DOF_to_mDOFs.ptrs[DOF]:DOF_to_mDOFs.ptrs[DOF+1]-1
      I[q] = DOF
    end
  end
  J = collect(DOF_to_mDOFs.data)
  V = collect(DOF_to_coeffs.data)
  constraint = sparse(I,J,V,n_DOFs,n_mDOFs)
  E * constraint
end

function build_evaluation(space::AbstractTrialFESpace,points::EvaluationPoints)
  build_evaluation(get_fe_space(space),points)
end

function num_dofs(space::FESpace)
  num_free_dofs(space) + num_dirichlet_dofs(space)
end

function get_diri_values(space::FESpace)
  _unwrap(a) = a 
  _unwrap(a::ConsecutiveParamArray) = get_all_data(a)
  ndofs = num_dofs(space)
  nfdofs = num_free_dofs(space)
  dv = get_dirichlet_values(space)
  diri_vals = similar(dv,ndofs)
  fill!(diri_vals,zero(eltype(dv)))
  if nfdofs < ndofs
    cellids = get_cell_dof_ids(space)
    cache = array_cache(cellids)
    _get_diri_values!(diri_vals,cache,dv,cellids,nfdofs)
  end
  _unwrap(diri_vals)
end

abstract type NeuralProjection end

get_space(a::NeuralProjection) = @abstractmethod
get_points(a::NeuralProjection) = @abstractmethod
get_projection(a::NeuralProjection) = @abstractmethod
get_dirichlet(a::NeuralProjection) = @abstractmethod

project(a::NeuralProjection,data) = @notimplemented
interpolate(a::NeuralProjection,data) = @notimplemented

# point values, of size (D,N,K) → dof values, of size (1,ndofs,K). In general the DoFs are
# not grouped by component, so there is no channel dimension after the projection
function project(a::NeuralProjection,data::AbstractData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  amat = TData.(_project(a,mat))
  reshape(amat,1,:,K)
end

function interpolate(a::NeuralProjection,data::AbstractData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  _interpolate(a,mat)
end

_project(a::NeuralProjection,x) = @abstractmethod

Projection(args...) = @abstractmethod

struct NoProjection <: NeuralProjection end

Projection() = NoProjection()

project(::NoProjection,data::AbstractData) = data
_project(::NoProjection,x) = x
_interpolate(::NoProjection,x) = x

Base.:∘(a::NoProjection,b::NeuralProjection) = b
Base.:∘(a::NeuralProjection,b::NoProjection) = a

struct LinearProjection{A<:FESpace,B<:EvaluationPoints,C<:AbstractArray,D<:AbstractArray} <: NeuralProjection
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

function Projection(space::MultiFieldFESpace,points::EvaluationPoints)
  P,diri = map(space) do f
    P = build_projection(f,points)
    diri = get_diri_values(f)
    P,diri
  end |> tuple_of_arrays
  LinearProjection(space,points,P,diri)
end

get_space(a::LinearProjection) = a.space
get_points(a::LinearProjection) = a.points
get_projection(a::LinearProjection) = a.projection
get_dirichlet(a::LinearProjection) = a.dirichlet

_project(a::LinearProjection,x) = a.projection * x

function _interpolate(a::LinearProjection,x)
  nf = num_free_dofs(a.space)
  Px = a.projection * x
  @views Pxf = ConsecutiveParamArray(Px[1:nf,:])
  FEFunction(a.space,Pxf)
end

function Base.:∘(a::LinearProjection,b::LinearProjection)
  Pb2b = b.projection # ndofs_b x npoints_b
  Pb2a = build_evaluation(b.space,a.points) # npoints_a x ndofs_b
  Pa2a = a.projection # ndofs_a x npoints_a
  change_basis = Pa2a * Pb2a # ndofs_a x ndofs_b

  P = change_basis * Pb2b
  d = change_basis * b.dirichlet .+ a.dirichlet
  
  LinearProjection(a.space,b.points,P,d)
end

const MulfiFieldLinearProjection{
  B<:EvaluationPoints,
  C<:AbstractVector{<:AbstractMatrix},
  D<:AbstractVector{<:AbstractArray}
} = LinearProjection{<:MultiFieldFESpace,B,C,D}

Base.length(a::MulfiFieldLinearProjection) = length(a.space)

function Base.getindex(a::MulfiFieldLinearProjection,field::Int)
  LinearProjection(a.space[field],a.points,a.projection[field],a.dirichlet[field])
end

# the DoFs are stacked field by field: the result has size (1,∑ᵢ num_dofs(space[i]),K)
function project(a::MulfiFieldLinearProjection,data::AbstractData)
  offsets = _field_comp_offsets(a.space)
  projecs = map(1:num_fields(a.space)) do field
    ids = offsets[field]:offsets[field+1]-1
    @views project(a[field],data[ids,:,:])
  end
  reduce(hcat,projecs)
end

function interpolate(a::MulfiFieldLinearProjection,data::AbstractData)
  offsets = _field_comp_offsets(a.space)
  fv = zero_free_values(a.space)
  interps = map(1:num_fields(a.space)) do field
    ids = offsets[field]:offsets[field+1]-1
    fvfield = MultiField.restrict_to_field(a.space,fv,field)
    interpfield = @views interpolate(a[field],data[ids,:,:])
    copyto!(fvfield,get_free_dof_values(interpfield))
    interpfield
  end
  MultiFieldFEFunction(fv,a.space,interps)
end

function Base.:∘(a::MulfiFieldLinearProjection,b::MulfiFieldLinearProjection)
  @check length(a) == length(b) "The projections must have the same number of fields"
  P,diri = map(1:length(a)) do field
    ab = a[field] ∘ b[field]
    get_projection(ab),get_dirichlet(ab)
  end |> tuple_of_arrays
  LinearProjection(a.space,b.points,P,diri)
end

"""
    struct RieszProjection{A<:LinearProjection,B<:AbstractArray,S} <: NeuralProjection
      projection::A
      riesz::B
      style::S
    end

Riesz projection onto an FE space `Va` in the norm `style` (`L2()` or `H1()`), whose
Gram matrix `Ra` is stored in `riesz`. The data is only known at the evaluation points,
so it is first interpolated onto an FE space `Vb` whose nodes belong to the points:

- `RieszProjection(Va,points;style)` takes `Vb = Va`. The interpolant is already in `Va`,
  so its projection is the interpolant itself, i.e. the same as `Projection(Va,points)`.
  The riesz matrix is then only used as the norm of a loss (see [`ProjectionLoss`](@ref));
- `RieszProjection(Va,points;style) ∘ Projection(Vb,points)` is the projection onto `Va`
  of the interpolant in `Vb`: `Ra⁻¹ * Cab * Pb`, where `Cab[i,j] = (ψᵃᵢ,ψᵇⱼ)` is the inner
  product associated with `style`.

With `lumped = true` (L² only) `Ra` is the row-sum lumped mass matrix. Dirichlet DoFs are
treated as any other dof: no boundary value is imposed. For a multi-field space there is
one riesz matrix per field.
"""
struct RieszProjection{A<:LinearProjection,B<:AbstractArray,S} <: NeuralProjection
  projection::A
  riesz::B
  style::S
end

function RieszProjection(proj::LinearProjection;lumped=false,style=L2())
  space = get_space(proj)
  R = lumped && style == L2() ? build_lumped_mass(space) : build_operator(space;style)
  RieszProjection(proj,R,style)
end

function RieszProjection(proj::MulfiFieldLinearProjection;lumped=false,style=L2())
  R = map(proj.space) do V
    lumped && style == L2() ? build_lumped_mass(V) : build_operator(V;style)
  end
  RieszProjection(proj,R,style)
end

function RieszProjection(space::FESpace,points::EvaluationPoints;kwargs...)
  proj = Projection(space,points)
  RieszProjection(proj;kwargs...)
end

H1Projection(args...;kwargs...) = RieszProjection(args...;style=H1(),kwargs...)
L2Projection(args...;kwargs...) = RieszProjection(args...;style=L2(),kwargs...)

const MultiFieldRieszProjection{A<:MulfiFieldLinearProjection,B<:AbstractArray,S} = RieszProjection{A,B,S}

Base.length(a::MultiFieldRieszProjection) = length(a.projection)
Base.getindex(a::MultiFieldRieszProjection,field::Int) = RieszProjection(a.projection[field],a.riesz[field],a.style)

get_space(a::RieszProjection) = get_space(a.projection)
get_points(a::RieszProjection) = get_points(a.projection)
get_projection(a::RieszProjection) = get_projection(a.projection)
get_dirichlet(a::RieszProjection) = get_dirichlet(a.projection)

project(a::RieszProjection,data::AbstractData) = project(a.projection,data)
interpolate(a::RieszProjection,data::AbstractData) = interpolate(a.projection,data)

function Base.:∘(a::RieszProjection,b::LinearProjection)
  Pb = get_projection(b) # ndofs_b x npoints_b
  C = build_operator(get_space(b),get_space(a);style=a.style) # ndofs_a x ndofs_b
  change_basis = a.riesz \ Matrix(C) # ndofs_a x ndofs_b

  P = change_basis * Pb
  d = change_basis * get_dirichlet(b)

  LinearProjection(get_space(a),get_points(b),P,d)
end

function Base.:∘(a::MultiFieldRieszProjection,b::MulfiFieldLinearProjection)
  @check length(a) == length(b) "The projections must have the same number of fields"
  P,diri = map(1:length(a)) do field
    ab = a[field] ∘ b[field]
    get_projection(ab),get_dirichlet(ab)
  end |> tuple_of_arrays
  LinearProjection(get_space(a),get_points(b),P,diri)
end

Base.:∘(a::RieszProjection,b::RieszProjection) = a ∘ b.projection
Base.:∘(a::LinearProjection,b::RieszProjection) = a ∘ b.projection

traceable(a) = @abstractmethod
traceable(a::AbstractArray{<:Number}) = TData.(a)
traceable(a::AbstractSparseMatrix) = TraceableSparseMatrix(a)
traceable(a::ParamSparseMatrix) = TraceableSparseMatrix(a)
traceable(a::AbstractVector{<:AbstractArray}) = map(traceable,a)

traceable(a::NeuralProjection) = a 
traceable(a::LinearProjection) = TraceableProjection(traceable(a.projection),traceable(a.dirichlet))
traceable(a::RieszProjection) = traceable(a.projection)

struct TraceableSparseMatrix{A<:AbstractVector,B<:AbstractArray} <: AbstractMatrix{TData}
  rows::A
  cols::A
  vals::B
  m::Int
  n::Int
end

Base.size(a::TraceableSparseMatrix) = (a.m,a.n)
Base.getindex(a::TraceableSparseMatrix,i::Int,j::Int) = @notimplemented

function TraceableSparseMatrix(a::SparseMatrixCSC)
  I,J,V = findnz(a)
  m,n = size(a)
  TraceableSparseMatrix(I,J,TData.(V),m,n)
end

function TraceableSparseMatrix(a::ConsecutiveParamSparseMatrixCSC)
  I,J,V = findnz(a)
  m,n = innersize(a)
  TraceableSparseMatrix(I,J,TData.(get_all_data(V)),m,n)
end

# used for the losses

struct TraceableProjection{A,B} <: NeuralProjection
  projection::A
  dirichlet::B
end

function TraceableProjection(a::LinearProjection)
  TraceableProjection(
    traceable(a.projection),
    traceable(a.dirichlet)
  )
end

get_projection(a::TraceableProjection) = a.projection
get_dirichlet(a::TraceableProjection) = a.dirichlet

_project(a::TraceableProjection,x) = a.projection*x

function Base.:*(a::TraceableSparseMatrix,x::AbstractMatrix)
  _row_vals(v::AbstractVector) = reshape(v,1,:)
  _row_vals(v::AbstractMatrix) = permutedims(v,(2,1))
  x′ = permutedims(x,(2,1))
  y′ = gather(x′,a.cols) .* _row_vals(a.vals)
  dstsize = (size(x,2),a.m)
  y = scatter(+,y′,a.rows;dstsize)
  permutedims(y,(2,1))
end

struct TraceableRieszProjection{A<:TraceableProjection,B} <: NeuralProjection
  projection::A
  riesz::B
end

function TraceableProjection(a::RieszProjection)
  tproj = TraceableProjection(a.projection)
  nfdofs = num_free_dofs(get_space(a.projection))
  # dense, in double precision: the factor is dense anyway, and CHOLMOD does not support
  # single precision
  friesz = Matrix{Float64}(a.riesz[1:nfdofs,1:nfdofs])
  L = cholesky(Symmetric(friesz)).L
  TraceableRieszProjection(tproj,TData.(Matrix(inv(L)')))
end

_project(a::TraceableRieszProjection,x) = _project(a.projection,x)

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
  diri_vals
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
  diri_vals
end

function _cell_to_point_ids(trian::Triangulation,x::CellPoints{D}) where D
  trian_points = get_triangulation(x.cellpoint)
  # point ids in the global numbering of `get_points(x)`, per cell of trian_points
  pcell_to_pids = _table_of_offsets(get_data(x.cellpoint))
  trian === trian_points && return pcell_to_pids

  model = get_background_model(trian)
  model_points = get_background_model(trian_points)
  @notimplementedif model !== model_points
  @notimplementedif num_cell_dims(trian) != D

  sglue = get_glue(trian,Val(D))
  pglue = get_glue(trian_points,Val(D))
  mcell_to_pids = extend(pcell_to_pids,pglue.mface_to_tface)
  scell_to_pids = lazy_map(Reindex(mcell_to_pids),sglue.tface_to_mface)
  return Table(scell_to_pids)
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

# cell → consecutive ids of its points: cell 1 → 1:n1, cell 2 → n1+1:n1+n2, ...
function _table_of_offsets(cellpoints)
  ptrs = zeros(Int32,length(cellpoints)+1)
  cache = array_cache(cellpoints)
  for cell in eachindex(cellpoints)
    ptrs[cell+1] = length(getindex!(cache,cellpoints,cell))
  end
  length_to_ptrs!(ptrs)
  data = collect(Int32(1):Int32(ptrs[end]-1))
  Table(data,ptrs)
end

_component(v::Number,c::Integer) = (@check c == 1; v)
_component(v::MultiValue,c::Integer) = v.data[c]

function _field_comp_offsets(V::MultiFieldFESpace)
  offsets = zeros(Int16,1+length(V))
  for (i,f) in enumerate(V)
    offsets[i+1] = _num_comps(get_fe_dof_basis(f))
  end
  length_to_ptrs!(offsets)
  offsets
end

function _to_mf_dof(dof::Integer,nfree::Integer)
  if dof > 0
    return dof
  else
    return nfree - dof
  end
end

function get_measure(U)
  Ω = get_triangulation(U)
  order = get_polynomial_order(U)
  Measure(Ω,2*order)
end

# row-sum lumping, exact on constants
function build_lumped_mass(V::SingleFieldFESpace)
  d = vec(sum(build_operator(V,V,style=L2());dims=2))
  @check all(d .> 0) "Row-sum lumping needs positive row sums (they vanish e.g. for P2 simplices)"
  spdiagm(d)
end

function build_operator(U::SingleFieldFESpace,V::SingleFieldFESpace=U;style=L2())
  form = RBSteady.get_form(style,U,V)
  assem = extended_assembler(SparseMatrixAssembler(U,V),U,V)
  matdata = collect_extended_cell_matrix(form,U,V)
  assemble_matrix(assem,matdata)
end

build_operator(U::AbstractTrialFESpace,V::SingleFieldFESpace=U;kwargs...) = build_operator(get_fe_space(U),V;kwargs...)
build_operator(U::SingleFieldFESpace,V::AbstractTrialFESpace;kwargs...) = build_operator(U,get_fe_space(V);kwargs...)
build_operator(U::AbstractTrialFESpace,V::AbstractTrialFESpace;kwargs...) = build_operator(get_fe_space(U),get_fe_space(V);kwargs...)

function build_extended_operator(style::AssembleOperator,op::ParamFEOperator)
  build_extended_operator(style,get_test(op))
end

function build_extended_operator(style::AssembleOperator,V::FESpace)
  A = RBSteady._assemble_operator(style,V,V)
  _extend(A,V)
end

function RBSteady.get_l2_form(U::SingleFieldFESpace,V::SBMFESpace)
  dΩ = RBSteady._meas(U,V)
  return (u,v) -> ∫(V.α*v⋅u)dΩ
end

function RBSteady.get_h1_form(U::SingleFieldFESpace,V::SBMFESpace)
  dΩ = RBSteady._meas(U,V)
  return (u,v) -> ∫(V.α*(v⋅u + ∇(v)⊙∇(u)))dΩ
end

function FESpaces.SparseMatrixAssembler(
  mat,
  vec,
  U::SBMFESpace,
  V::SingleFieldFESpace,
  strategy::AssemblyStrategy=FESpaces.DefaultAssemblyStrategy()
  )

  SparseMatrixAssembler(mat,vec,U.space,V,strategy)
end

function extended_assembler(a::GenericSparseMatrixAssembler,U::FESpace,V::FESpace)
  GenericSparseMatrixAssembler(
    get_matrix_builder(a),
    get_vector_builder(a),
    Base.OneTo(num_dofs(V)),
    Base.OneTo(num_dofs(U)),
    FESpaces.get_assembly_strategy(a)
  )
end

function collect_extended_cell_matrix(f,U::SingleFieldFESpace,V::SingleFieldFESpace)
  v = get_fe_basis(V)
  u = get_trial_fe_basis(U)
  cellvals,_cellrows,_cellcols = collect_cell_matrix(U,V,f(u,v))
  cellrows = map(r -> _extended_cell_dof_ids(r,V),_cellrows)
  cellcols = map(c -> _extended_cell_dof_ids(c,U),_cellcols)
  (cellvals,cellrows,cellcols)
end

function _extended_cell_dof_ids(cellids,V::SingleFieldFESpace)
  nf = num_free_dofs(V)
  k = GridapROMs.Extensions.BGCellDofIds(cellids,Base.OneTo(nf),nf+1:num_dofs(V))
  lazy_map(k,1:length(cellids))
end

function _extend(A,V::SingleFieldFESpace)
  i,j,v = findnz(A)
  ne = num_dofs(V) - num_free_dofs(V)
  ie = vcat(i,num_free_dofs(V)+1:num_dofs(V))
  je = vcat(j,num_free_dofs(V)+1:num_dofs(V))
  ve = vcat(v,fill(one(eltype(v)),ne))
  sparse(ie,je,ve,num_dofs(V),num_dofs(V))
end

function _extend(A::ParamSparseMatrix,V::SingleFieldFESpace)
  i,j,v = findnz(A)
  pl = param_length(A)
  ne = num_dofs(V) - num_free_dofs(V)
  ie = vcat(i,num_free_dofs(V)+1:num_dofs(V))
  je = vcat(j,num_free_dofs(V)+1:num_dofs(V))
  ve = vcat(v.data,fill(one(eltype2(v)),ne,pl))
  sparse(ie,je,ConsecutiveParamArray(ve),num_dofs(V),num_dofs(V))
end