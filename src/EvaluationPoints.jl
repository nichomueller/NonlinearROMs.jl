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
NodalPoints(V::FESpace) = NodalPoints(get_triangulation(V))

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

# flattened cell by cell
interp(a::CellField,x::CellPoints) = collect1d(a(x.cellpoint))
interp(a::Function,x::CellPoints) = collect1d(lazy_map(Broadcasting(a),get_cell_coordinates(x)))
interp(b::FeatureBundle,x::CellPoints) = map(a ->interp(a,x),b.bundle)

get_points(x::CellPoints) = collect1d(get_cell_coordinates(x))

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

"""
    get_cell_dof_points(celldofs::CellDof) -> CellPoint

The nodes of the DoF basis of every cell, in the domain of `celldofs`. Unlike
`get_cell_points(celldofs)`, it also handles the DoF bases Gridap wraps (e.g. the
Piola-mapped, sign-corrected moment DoFs of Raviart-Thomas spaces).
"""
function get_cell_dof_points(celldofs::CellDof)
  cell_nodes = lazy_map(_dof_nodes,get_data(celldofs))
  CellPoint(cell_nodes,get_triangulation(celldofs),DomainStyle(celldofs))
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
  return reshape(a,1,length(a),1)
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

function dataset(a::AbstractArray{<:AbstractArray})
  @notimplementedif !isbitstype(T)
  D = length(a)
  N = length(testitem(a))
  data = zeros(TData,D,N,1)
  @inbounds for d in 1:D
    ad = a[d]
    for i in 1:N
      data[d,i,1] = ad[i]
    end
  end
  return data
end

# it may be that the evaluated features have eltype Point with different dimension
function dataset(a::AbstractArray{<:AbstractArray{<:Point}})
  N = length(testitem(a))
  offsets = zeros(Int16,1+length(a))
  @inbounds for j in eachindex(a)
    @check length(a[j]) == N "All bundle elements must share the same number of points"
    offsets[j+1] = num_indep_components(eltype(a[j]))
  end
  length_to_ptrs!(offsets)
  D = offsets[end]-1
  data = zeros(TData,D,N,1)
  @inbounds for (j,aj) in enumerate(a)
    pini = offsets[j]
    pend = offsets[j+1]-1
    for i in eachindex(aj)
      aji = aj[i]
      for (lp,p) in enumerate(pini:pend)
        data[p,i,1] = aji.data[lp]
      end
    end
  end
  return data
end

# it may be that the evaluated features have eltype Point with different dimension
function dataset(a::AbstractArray{<:AbstractArray{<:ParamBlock}}) where T
  @notimplementedif !isbitstype(T)
  D = length(a)
  N = length(testitem(a))
  K = param_length(testitem(testitem(a)))
  data = zeros(TData,D,N,K)
  @inbounds for (j,aj) in enumerate(a)
    for aji in aj
      for k in 1:K
        data[j,i,k] = param_getindex(aji,k)
      end
    end
  end
  return data
end

function dataset(a::AbstractArray{<:AbstractArray{<:ParamBlock{<:Point}}})
  N = length(testitem(testitem(a)))
  offsets = zeros(Int16,1+length(a))
  @inbounds for i in eachindex(a)
    @check length(a[i]) == N "All bundle elements must share the same number of points"
    offsets[i+1] = num_indep_components(eltype(testitem(a[i])))
  end
  length_to_ptrs!(offsets)
  D = offsets[end]-1
  N = length(testitem(a))
  K = param_length(testitem(testitem(a)))
  data = zeros(TData,D,N,K)
  @inbounds for (i,ai) in enumerate(a)
    pini = offsets[i]
    pend = offsets[i+1]-1
    for j in eachindex(ai)
      # aij = ai[j]
      # for (lp,p) in enumerate(pini:pend)
      #   data[p,j,1] = aij.data[lp]
      # end
      for k in 1:K
        abik = param_getindex(abi,k)
        for d in 1:D
          data[o+d,i,k] = abik.data[d]
        end
      end
    end
  end
  return data
end

# utils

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