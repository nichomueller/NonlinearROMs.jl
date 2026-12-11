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

# fetches the column ids: matches the DoF nodes of a cell against the candidate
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
  I = Int[]
  J = Int[]
  V = T[]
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

# needed for the L2 projection

function weight_map(quad::CellQuadrature)
  dds = quad.data_domain_style
  ids = quad.integration_domain_style
  if dds == ids
    quad.cell_weight
  elseif dds == ReferenceDomain() && ids == PhysicalDomain()
    cell_Jt = lazy_map(∇,get_cell_map(quad.trian))
    cell_Jtx = lazy_map(evaluate,cell_Jt,quad.cell_point)
    cell_meas = lazy_map(Broadcasting(meas),cell_Jtx)
    lazy_map(Broadcasting(*),quad.cell_weight,cell_meas)
  elseif dds == ReferenceDomain() && ids == ReferenceDomain()
    cell_map = Fill(GenericField(identity),num_cells(quad.trian))
    cell_Jt = lazy_map(∇,cell_map)
    cell_Jtx = lazy_map(evaluate,cell_Jt,quad.cell_point)
    cell_meas = lazy_map(Broadcasting(meas),cell_Jtx)
    lazy_map(Broadcasting(*),quad.cell_weight,cell_meas)
  else
    @notimplemented
  end
end

function build_quad_weights(space::FESpace,dΩ::Measure)
  dΩ = get_measure(space)
  nc = _num_comps(get_fe_dof_basis(space))
  w = reduce(vcat,weight_map(dΩ.quad))
  Diagonal(repeat(w;inner=nc))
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

project(a::NeuralProjection,data) = @notimplemented
interpolate(a::NeuralProjection,data) = @notimplemented

function project(a::NeuralProjection,data::AbstractData)
  D,N,K = size(data)
  mat = reshape(data,D*N,K)
  amat = TData.(_project(a,mat))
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

struct LinearProjection{A<:FESpace,B<:EvaluationPoints,C,D} <: NeuralProjection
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

function L2Projection(space::FESpace,points::EvaluationPoints;lumped=false)
  M = lumped ? assemble_lumped_mass(space) : assemble_mass(space) # ndofs x ndofs
  E = build_evaluation(space,points) # npoints x ndofs
  W = build_quad_weights(space,points) # npoints x npoints
  P = M \ (E' * W)
  diri = get_diri_values(space)
  LinearProjection(space,points,P,diri)
end

const ParamLinearProjection{A<:FESpace,B<:EvaluationPoints,D} = LinearProjection{A,B,<:AbstractParamMatrix,D}

_project(a::LinearProjection,x) = a.projection * x .+ a.dirichlet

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

function Projection(space::MultiFieldFESpace,points::EvaluationPoints)
  P,diri = map(space) do f
    P = build_projection(f,points)
    diri = get_diri_values(f)
    P,diri
  end |> tuple_of_arrays
  LinearProjection(space,points,P,diri)
end

function L2Projection(space::MultiFieldFESpace,points::EvaluationPoints)
  P,diri = map(space) do f
    M = assemble_lumped_mass(f)
    P = build_projection(f,points)
    diri = get_diri_values(f)
    M \ Matrix(P),diri
  end |> tuple_of_arrays
  LinearProjection(space,points,P,diri)
end

const MulfiFieldLinearProjection{B<:EvaluationPoints,C<:AbstractMatrix,D} = LinearProjection{<:MultiFieldFESpace,B,C,D}

Base.length(a::MulfiFieldLinearProjection,field::Int) = length(a.space)
function Base.getindex(a::MulfiFieldLinearProjection,field::Int)
  LinearProjection(a.space[field],a.points,a.projection[field],a.dirichlet[field])
end

function interpolate(a::MulfiFieldLinearProjection,data::AbstractData)
  nc = map(_num_comps,a.space)
  offsets = cumsum((0,nc[1:end-1]...))
  interps = map(enumerate(a.space)) do (field,f)
    rows = offsets[field]+1:offsets[field]+nc[field]
    @views interpolate(a[field],data[rows,:,:])
  end
  fv = mortar(map(get_free_dof_values,interps))
  MultiFieldFEFunction(fv,a.space,interps)
end

function _interpolate(a::MulfiFieldLinearProjection,x)
  N = num_points(a.points)
  K = size(x,2)
  nc = map(f -> num_indep_components(_dof_type(get_fe_dof_basis(f))),a.space)
  D = sum(nc)
  xmat = reshape(x,D,N,K)
  offsets = cumsum((0,nc[1:end-1]...))
  free_blocks = map(enumerate(a.space)) do (field,f)
    rows = offsets[field]+1:offsets[field]+nc[field]
    @views xf = reshape(xmat[rows,:,:],nc[field]*N,K)
    Pxf = _p_apply(a.projection[field],xf)
    @views Pxf[1:num_free_dofs(f),:]
  end
  FEFunction(a.space,ConsecutiveParamArray(vcat(free_blocks...)))
end

traceable(a::NeuralProjection) = a 
traceable(a::LinearProjection) = TraceableProjection(a.projection,a.dirichlet)

# used for the losses
struct TraceableProjection{A,B} <: NeuralProjection
  projection::A
  dirichlet::B
end

_project(a::TraceableProjection,x) = a.projection * x .+ a.dirichlet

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

function _to_mf_dof(dof::Integer,nfree::Integer)
  if dof > 0
    return dof
  else
    return nfree - dof
  end
end

function get_measure(V)
  Ω = get_triangulation(V)
  order = get_polynomial_order(V)
  Measure(Ω,2*order)
end

function assemble_lumped_mass(V::SingleFieldFESpace)
  dΩ = RBSteady._meas(V,V)
  d = assemble_vector(v -> ∫(v)dΩ,V)
  dfull = ones(eltype(d),num_dofs(V))
  dfull[1:length(d)] = d
  spdiagm(dfull)
end

function assemble_mass(V::SingleFieldFESpace)
  assemble_extended_operator(L2(),V)
end

function assemble_extended_operator(style::AssembleOperator,V::SingleFieldFESpace)
  A = RBSteady._assemble_operator(style,V,V)
  _extend!(A,V)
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

function _extend!(A,V)
  i,j,v = findnz(A)
  ne = num_dofs(V) - num_free_dofs(V)
  ie = vcat(i,num_free_dofs(V)+1:num_dofs(V))
  je = vcat(j,num_free_dofs(V)+1:num_dofs(V))
  ve = vcat(v,fill(one(eltype(v)),ne))
  sparse(ie,je,ve,num_dofs(V),num_dofs(V))
end

function _extend!(A::ParamSparseMatrix,V)
  i,j,v = findnz(A)
  ne = num_dofs(V) - num_free_dofs(V)
  pl = param_length(A)
  ie = vcat(i,num_free_dofs(V)+1:num_dofs(V))
  je = vcat(j,num_free_dofs(V)+1:num_dofs(V))
  ve = vcat(v.data,fill(one(eltype(v.data)),ne,pl))
  sparse(ie,je,ConsecutiveParamArray(ve),num_dofs(V),num_dofs(V))
end