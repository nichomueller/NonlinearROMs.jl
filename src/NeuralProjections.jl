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
      ids::Vector{Int}
    end

Basis of the point values of a `T`-valued field at the DoF nodes of one cell,
embedded in a set of [`EvaluationPoints`](@ref): `ids[j]` is the (global) index of
the evaluation point coinciding with the `j`-th DoF node of the cell. There is one
[`IndicatorField`](@ref) per (node, component), ordered point-major: member
`(j-1)*ncomp + c` (`ncomp = num_indep_components(T)`) is the value of component `c`
at evaluation point `ids[j]`, i.e. column `(ids[j]-1)*ncomp + c` of the global
"points × components" space (see [`get_columns`](@ref)).

Evaluated at the cell's DoF nodes, it returns the "identity" matrix of size
`(nnodes, nnodes*ncomp)`, whose `(k,(j-1)*ncomp+c)` entry is `e_c` if `k == j` and zero
otherwise (nodes are identified by position, not by coordinates). Hence, applying
the cell's DoF basis to its members returns the matrix mapping the values at the
evaluation points `ids` to the cell's DoF values: a selection for nodal
(Lagrangian) DoFs, and the moment weights for moment-based DoFs (Raviart-Thomas,
Nédélec).
"""
struct IndicatorBasis{T} <: AbstractVector{IndicatorField{T}}
  ids::Vector{Int}
end

IndicatorBasis(::Type{T},ids::AbstractVector{<:Integer}) where T = IndicatorBasis{T}(collect(Int,ids))

num_nodes(a::IndicatorBasis) = length(a.ids)

Base.size(a::IndicatorBasis{T}) where T = (num_nodes(a)*num_indep_components(T),)

function Base.getindex(a::IndicatorBasis{T},i::Integer) where T
  nc = num_indep_components(T)
  IndicatorField{T}(div(i-1,nc)+1,mod(i-1,nc)+1,num_nodes(a))
end

"""
    get_columns(a::IndicatorBasis) -> Vector{Int}

Global columns (in the "evaluation points × components" space) of the members of
`a`, i.e. of the columns of the cell matrix obtained applying the cell's DoF basis.
"""
function get_columns(a::IndicatorBasis{T}) where T
  nc = num_indep_components(T)
  [(id-1)*nc + c for id in a.ids for c in 1:nc]
end

function Arrays.return_cache(a::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  CachedArray(zeros(T,length(x),length(a)))
end

function Arrays.evaluate!(cache,a::IndicatorBasis{T},x::AbstractVector{<:Point}) where T
  @check length(x) == num_nodes(a)
  setsize!(cache,(length(x),length(a)))
  v = cache.array
  fill!(v,zero(T))
  nc = num_indep_components(T)
  for j in 1:num_nodes(a), c in 1:nc
    v[j,(j-1)*nc+c] = _one(T,c)
  end
  v
end

"""
    indicator_basis(celldofs::CellDof,x::EvaluationPoints;tol) -> CellField
    indicator_basis(V::SingleFieldFESpace,x::EvaluationPoints=EvaluationPoints(V);tol) -> CellField

Cell-wise [`IndicatorBasis`](@ref) on the DoF nodes of `celldofs` (or of
`get_fe_dof_basis(V)`), in the domain of the DoF basis, embedded in the evaluation
points `x`: every DoF node is matched (up to `tol`) to the evaluation point it
coincides with. A DoF node that is not one of the evaluation points gets id `0`;
this is only allowed if no free DoF depends on it (checked by
[`build_projection`](@ref)), since otherwise the DoFs cannot be computed from the
point values at `x` (interpolation is not defined): use an L² projection instead.
"""
function indicator_basis(celldofs::CellDof,x::EvaluationPoints;kwargs...)
  T = _dof_type(testitem(get_data(celldofs)))
  cell_ids = _cell_point_ids(celldofs,x;kwargs...)
  cell_basis = map(ids -> IndicatorBasis(T,ids),cell_ids)
  GenericCellField(cell_basis,get_triangulation(celldofs),DomainStyle(celldofs))
end

function indicator_basis(space::SingleFieldFESpace,x::EvaluationPoints=EvaluationPoints(space);kwargs...)
  indicator_basis(get_fe_dof_basis(space),x;kwargs...)
end

"""
    build_projection(space::SingleFieldFESpace,x::EvaluationPoints;tol) -> (cell_mats,cell_rows,cell_cols)

Cell contributions of the (interpolation) operator mapping the values of a field at
the evaluation points `x` (columns: `(point-1)*ncomp + comp`) to the DoFs of `space`.
For every cell, `cell_mats[c][i,k]` is the weight of column `cell_cols[c][k]` in DoF
`cell_rows[c][i]` (a cell DoF id: negative for Dirichlet DoFs). A DoF shared by
several cells is the same functional computed in each of them: when assembling,
keep one contribution per DoF, do not sum them. Column `0` marks a DoF node that is
not an evaluation point (e.g. a Dirichlet node, when `x` only holds the free DoF
nodes): only Dirichlet DoFs may depend on it, otherwise an error is thrown.
"""
function build_projection(space::SingleFieldFESpace,x::EvaluationPoints;kwargs...)
  celldofs = get_fe_dof_basis(space)
  ψ = get_data(indicator_basis(celldofs,x;kwargs...))
  # the DoF basis is applied to one field at a time: Gridap's wrapped DoF bases
  # (e.g. Raviart-Thomas) do not support being applied to a basis of fields
  cell_mats = map(get_data(celldofs),ψ) do dofs,basis
    reduce(hcat,map(f -> evaluate(dofs,f),basis))
  end
  cell_cols = map(get_columns,ψ)
  cell_rows = get_cell_dof_ids(space)
  _check_free_dofs_matched(cell_mats,cell_rows,cell_cols)
  cell_mats,cell_rows,cell_cols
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

# matching of the DoF nodes with the evaluation points

# free DoFs must only depend on DoF nodes that are evaluation points
function _check_free_dofs_matched(cell_mats,cell_rows,cell_cols)
  cache = array_cache(cell_rows)
  for cell in eachindex(cell_mats)
    rows = getindex!(cache,cell_rows,cell)
    mat,cols = cell_mats[cell],cell_cols[cell]
    for (i,dof) in enumerate(rows), (k,col) in enumerate(cols)
      dof > 0 && col == 0 && !iszero(mat[i,k]) && _no_match_error(dof)
    end
  end
end

# DoF nodes of every cell, in physical coordinates
function _cell_physical_dof_nodes(celldofs::CellDof)
  get_data(change_domain(get_cell_dof_points(celldofs),PhysicalDomain()))
end

# default matching tolerance, relative to the size of the point cloud
function _default_tol(points::AbstractVector{<:Point})
  scale = maximum(p -> maximum(abs,Tuple(p)),points;init=zero(eltype(eltype(points))))
  sqrt(eps(Float64))*max(one(scale),scale)
end

function _no_match_error(dof)
  error("""
  The free DoF $dof depends on a DoF node that is not one of the evaluation points: it cannot be
  computed from the point values at these evaluation points (interpolation is not
  defined). Use evaluation points containing the DoF nodes (e.g. EvaluationPoints(V)),
  or an L² projection.
  """)
end

# global evaluation-point id of every DoF node of every cell (0 if the node is not an
# evaluation point: allowed as long as only Dirichlet DoFs depend on it)
function _cell_point_ids(celldofs::CellDof,x::NodalPoints;tol=_default_tol(get_points(x)))
  points = get_points(x)
  tree = KDTree(reduce(hcat,map(p -> collect(Tuple(p)),points)))
  map(_cell_physical_dof_nodes(celldofs)) do nodes
    map(nodes) do node
      id,dist = nn(tree,collect(Tuple(node)))
      dist ≤ tol ? id : 0
    end
  end
end

# the evaluation points of a cell are searched among the cell's own points only;
# x must be defined on the cells of the triangulation of celldofs
function _cell_point_ids(celldofs::CellDof,x::CellPoints;tol=_default_tol(get_points(x)))
  cell_points = get_cell_coordinates(x)
  cell_nodes = _cell_physical_dof_nodes(celldofs)
  msg = "Evaluation points and DoF basis must be defined on the same cells"
  @check length(cell_points) == length(cell_nodes) msg
  offsets = cumsum([0;map(length,cell_points)])
  map(eachindex(cell_nodes)) do cell
    points = cell_points[cell]
    map(cell_nodes[cell]) do node
      k = findfirst(p -> norm(p-node) ≤ tol,points)
      isnothing(k) ? 0 : offsets[cell] + k
    end
  end
end