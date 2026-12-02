# TODO: add to GridapROMs
function Arrays.return_cache(k::Function,f::ParamBlock,x)
  fi = testitem(f)
  li = return_cache(k,fi,x)
  fix = evaluate!(li,k,fi,x)
  l = Vector{typeof(li)}(undef,param_length(f))
  g = Vector{typeof(fix)}(undef,param_length(f))
  for i in param_eachindex(f)
    l[i] = return_cache(k,param_getindex(f,i),x)
  end
  GenericParamBlock(g),l
end

function Arrays.evaluate!(cache,k::Function,f::ParamBlock,x)
  g,l = cache
  for i in param_eachindex(f)
    g.data[i] = evaluate!(l[i],k,param_getindex(f,i),x)
  end
  g
end

"""
    abstract type EvaluationPoints{D} end

Set of points in `R^D` where data (inputs, reference outputs) is sampled and the
network is evaluated. Evaluation points are only a sampling strategy: they carry
no DoF information. `interp(a,x)` returns the *point values* of `a` (scalars or
`VectorValue`s), and the FE spaces only come into play through the projections
of the network outputs/reference outputs onto the projection/loss spaces.

Subtypes:
- [`NodalPoints`](@ref): a flat set of points, each sampled once (e.g. the nodes
  of a conforming Lagrangian space, or arbitrary user-provided points);
- [`CellPoints`](@ref): points grouped by cell, sampled cell by cell (quadrature
  points, the nodes of a DG space, the moment quadrature nodes of a Raviart-Thomas
  or Nédélec space); points shared by several cells are sampled once per cell.
"""
abstract type EvaluationPoints{D} end

EvaluationPoints(args...) = @abstractmethod

"""
    discretise(a,x::EvaluationPoints)

Samples `a` (a `CellField`, a function of the coordinates, or a parameterised
version of either) at the points `x`, and converts the point values to a dataset.
"""
function discretise(a,x::EvaluationPoints)
  vals = interp(a,x)
  dataset(vals)
end

function discretise(a::RolloutData,x::EvaluationPoints)
  data = discretise(a.data,x)
  data1,data2 = split_stages(data,a)
  TwoStageBuckets(data1,data2,num_clusters(a))
end

function discretise(a::TransientParamFESolution,x::EvaluationPoints)
  map(a) do (t,ah)
    discretise(ah,x)
  end
end

interp(a,x::EvaluationPoints) = @abstractmethod
get_points(x::EvaluationPoints) = @abstractmethod
num_points(x::EvaluationPoints) = length(get_points(x))

"""
    struct NodalPoints{D,A<:AbstractVector{<:Point{D}}} <: EvaluationPoints{D}
      points::A
    end

A flat set of points, unrelated to any triangulation. Built from a vector of
`Point`s, from a `(D,N)` array of coordinates (channels first, as all the data of
this package), from the nodes of a `Grid`, or from a conforming Lagrangian space
(its free DoF nodes, see [`EvaluationPoints(::SingleFieldFESpace)`](@ref)).
"""
struct NodalPoints{D,A<:AbstractVector{<:Point{D}}} <: EvaluationPoints{D}
  points::A
end

NodalPoints(a::Grid) = NodalPoints(collect1d(get_node_coordinates(a)))

# `NodalPoints(get_triangulation(V))` would give every mesh node, free or
# Dirichlet -- but every row/column convention downstream (mass matrices,
# `build_projection`/`build_evaluation`, `InducedMeasure(::FESpace)`) is
# indexed by `1:num_free_dofs(V)` only, so this keeps strictly the free dof
# nodes, one per free dof, in free-dof order.
function NodalPoints(V::FESpace)
  celldofs = get_fe_dof_basis(V)
  xref = get_cell_dof_points(celldofs)
  xphys = get_data(change_domain(xref,PhysicalDomain()))
  cellids = get_cell_dof_ids(V)
  nfree = num_free_dofs(V)
  T = eltype(eltype(xphys))
  points = Vector{T}(undef,nfree)
  touched = falses(nfree)
  cachex = array_cache(xphys)
  cachei = array_cache(cellids)
  for cell in eachindex(cellids)
    xs = getindex!(cachex,xphys,cell)
    ids = getindex!(cachei,cellids,cell)
    for (i,dof) in enumerate(ids)
      if dof > 0 && !touched[dof]
        points[dof] = xs[i]
        touched[dof] = true
      end
    end
  end
  @check all(touched) "Not every free dof of $(nameof(typeof(V))) has an associated node"
  NodalPoints(points)
end

EvaluationPoints(x::AbstractVector{<:Point}) = NodalPoints(x)

# evaluating a CellField at arbitrary points requires a cell search
interp(a::CellField,x::NodalPoints) = a(x.points)
interp(a::Function,x::NodalPoints) = map(a,x.points)
interp(b::FeatureBundle,x::NodalPoints) = map(a ->interp(a,x),b.bundle)

get_points(x::NodalPoints) = x.points

"""
    struct CellPoints{D,A<:CellPoint} <: EvaluationPoints{D}
      cellpoint::A
    end

Points grouped by cell, stored as a Gridap `CellPoint` (which keeps the
triangulation and the domain the points are expressed in). Values are computed
cell by cell and flattened, so a point shared by `n` cells (e.g. a DG node at a
vertex, or a moment node on a face) yields `n` values, one per cell: nothing is
merged, and discontinuous fields are represented exactly.

Built from a `Triangulation` or `Grid` (the cell vertices), a `Measure` (the
quadrature points), or any `CellDatum` with cell points, e.g. the `CellDof` of
an FE space (its DoF basis nodes).
"""
struct CellPoints{D,A<:CellPoint} <: EvaluationPoints{D}
  cellpoint::A
  function CellPoints(cellpoint::A) where A<:CellPoint
    D = num_point_dims(get_triangulation(cellpoint))
    new{D,A}(cellpoint)
  end
end

for f in (:EvaluationPoints,:CellPoints), T in (:Grid,:Measure)
  @eval begin
    $f(a::$T) = CellPoints(get_cell_points(a))
  end
end

CellPoints(celldofs::CellDof) = CellPoints(get_cell_dof_points(celldofs))
CellPoints(V::FESpace) = CellPoints(get_fe_dof_basis(V))

# physical coordinates, per cell
function get_cell_coordinates(x::CellPoints)
  get_data(change_domain(x.cellpoint,PhysicalDomain()))
end

interp(a::CellField,x::CellPoints) = flatten1d(a(x.cellpoint))
interp(a::Function,x::CellPoints) = flatten1d(lazy_map(Broadcasting(a),get_cell_coordinates(x)))
interp(b::FeatureBundle,x::CellPoints) = map(a ->interp(a,x),b.bundle)

get_points(x::CellPoints) = reduce(vcat,get_cell_coordinates(x))

"""
    EvaluationPoints(V::SingleFieldFESpace) -> EvaluationPoints

The points needed to represent a function of `V`:
- conforming Lagrangian spaces: the free DoF nodes, as [`NodalPoints`](@ref)
  (one value per node, which is what nodal interpolation onto `V` needs);
- any other space: the nodes of the DoF basis, cell by cell, as
  [`CellPoints`](@ref). For DG spaces these are the per-cell Lagrangian nodes
  (coincident nodes of different cells are not merged); for moment-based spaces
  (Raviart-Thomas, Nédélec) they are the quadrature nodes of the moments.

Only the points are kept: mapping point values to the DoFs of `V` (nodal
interpolation, moments) is the job of the projection onto `V`.
"""
function EvaluationPoints(V::SingleFieldFESpace)
  if _is_nodal(V) && _is_conforming(V)
    NodalPoints(V)
  else
    CellPoints(V)
  end
end

# graphs

function build_graph(x::EvaluationPoints;kwargs...)
  build_graph(get_points(x);kwargs...)
end

function build_graph(x::EvaluationPoints,y::EvaluationPoints;kwargs...)
  build_graph(get_points(x),get_points(y);kwargs...)
end

# convert to dataset

function dataset(x::EvaluationPoints{D}) where D
  points = get_points(x)
  N = length(points)
  data = zeros(TData,D,N,1)
  @inbounds for (i,p) in enumerate(points)
    for d in 1:D 
      data[d,i,1] = p.data[d]
    end
  end
  return data
end

function dataset(a::AbstractArray{T}) where T
  @notimplementedif !isbitstype(T)
  return reshape(TData.(a),1,length(a),1)
end

function dataset(a::AbstractArray{<:Point{D}}) where D
  data = zeros(TData,D,length(a),1)
  @inbounds for i in eachindex(a)
    for d in 1:D
      data[d,i,1] = a[i].data[d]
    end
  end
  return data
end

function dataset(a::AbstractArray{<:ParamBlock{T}}) where T
  @notimplementedif !isbitstype(T)
  K = param_length(first(a))
  data = zeros(TData,1,length(a),K)
  @inbounds for i in eachindex(a)
    for k in 1:K
      data[1,i,k] = param_getindex(a[i],k)
    end
  end
  return data
end

function dataset(a::AbstractArray{<:ParamBlock{<:Point{D}}}) where D
  K = param_length(first(a))
  data = zeros(TData,D,length(a),K)
  @inbounds for i in eachindex(a)
    for k in 1:K
      aik = param_getindex(a[i],k)
      for d in 1:D
        data[d,i,k] = aik.data[d]
      end
    end
  end
  return data
end

# for feature bundles

# it may be that the evaluated features have isbits or Point eltypes
function dataset(a::Tuple{Vararg{AbstractArray}})
  N = length(first(a))
  offsets = zeros(Int16,1+length(a))
  @inbounds for (j,aj) in enumerate(a)
    @check length(aj) == N "All bundle elements must share the same number of points"
    T = eltype(aj)
    offsets[j+1] = num_indep_components(T)
  end
  length_to_ptrs!(offsets)
  D = offsets[end]-1
  data = zeros(TData,D,N,1)
  @inbounds for (j,aj) in enumerate(a)
    pini = offsets[j]
    pend = offsets[j+1]-1
    for (i,aji) in enumerate(aj)
      for (lp,p) in enumerate(pini:pend)
        data[p,i,1] = _component(aji,lp)
      end
    end
  end
  return data
end

function dataset(a::Tuple{Vararg{AbstractArray{<:ParamBlock}}})
  N = length(first(a))
  K = param_length(testitem(first(a)))
  offsets = zeros(Int16,1+length(a))
  @inbounds for (j,aj) in enumerate(a)
    @check length(aj) == N "All bundle elements must share the same number of points"
    T = eltype(testitem(aj))
    offsets[j+1] = num_indep_components(T)
  end
  length_to_ptrs!(offsets)
  D = offsets[end]-1
  data = zeros(TData,D,N,K)
  @inbounds for (j,aj) in enumerate(a)
    pini = offsets[j]
    pend = offsets[j+1]-1
    for (i,aji) in enumerate(aj)
      for k in 1:K
        ajik = param_getindex(aji,k)
        for (lp,p) in enumerate(pini:pend)
          data[p,i,k] = _component(ajik,lp)
        end
      end
    end
  end
  return data
end

# utils

flatten1d(a) = @notimplemented

function flatten1d(a::LazyArray{G,A}) where {G,T<:Number,A<:AbstractArray{T}}
  cache = array_cache(a)
  lengs = map(length,a)
  v = Vector{T}(undef,sum(lengs))
  count = 0
  for i in eachindex(a)
    ai = getindex!(cache,a,i)
    li = length(ai)
    for p in 1:li
      v[count+p] = ai[p]
    end
    count += li
  end
  return v
end

function flatten1d(a::LazyArray{G,A}) where {G,T<:Number,A<:ParamBlock{T}}
  cache = array_cache(a)
  item = getindex!(cache,a,1)
  len = length(a)
  plen = param_length(item)
  m = Matrix{T}(undef,plen,len)
  for j in eachindex(a)
    ai = getindex!(cache,a,j)
    for i in 1:plen
      m[i,j] = param_getindex(ai,i)
    end
  end
  return m
end

function get_cell_dof_points(celldofs::CellDof)
  cell_nodes = lazy_map(_dof_nodes,get_data(celldofs))
  CellPoint(cell_nodes,get_triangulation(celldofs),DomainStyle(celldofs))
end

_is_nodal(V::FESpace) = _is_nodal(get_fe_dof_basis(V))
_is_nodal(b::CellDof) = _is_nodal(testitem(get_data(b)))
_is_nodal(b::AbstractArray{T}) where T = T <: PointValue

_dof_type(a::CellDof) = _dof_type(testitem(get_data(a)))
_dof_type(b::LagrangianDofBasis{P,V}) where {P,V} = V
_dof_type(b::ReferenceFEs.MomentBasedDofBasis{P,V}) where {P,V} = V
_dof_type(b::ReferenceFEs.LinearCombinationDofVector) = _dof_type(b.predofs)
_dof_type(b::ReferenceFEs.MappedDofBasis) = _dof_type(b.dofs)

_dof_nodes(a::CellDof) = _dof_nodes(testitem(get_data(a)))
_dof_nodes(b::AbstractVector{<:Dof}) = get_nodes(b)
_dof_nodes(b::ReferenceFEs.LinearCombinationDofVector) = _dof_nodes(b.predofs)
_dof_nodes(b::ReferenceFEs.MappedDofBasis) = _dof_nodes(b.dofs)

function _is_conforming(V::FESpace)
  ids = get_cell_dof_ids(V)
  cache = array_cache(ids)
  touched = Set{Int}()
  for cell in eachindex(ids)
    cell_ids = getindex!(cache,ids,cell)
    for dof in cell_ids
      dof in touched && return true
      push!(touched,dof)
    end
  end
  return false
end