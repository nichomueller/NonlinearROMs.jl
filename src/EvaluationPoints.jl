# TODO: add to Gridap/GridapROMs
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

for T in (:MultiFieldFEFunction,:MultiFieldParamFEFunction)
  @eval begin
    
    function Arrays.return_cache(a::Interpolable{A,<:$T},x::Point) where A
      f = a.uh
      trian = get_triangulation(first(f))
      cache1 = CellData._point_to_cell_cache(a.searchmethod,trian)

      cache2 = ()
      for fi in f
        cell_f = get_array(fi)
        cell_f_cache = array_cache(cell_f)
        cf = testitem(cell_f)
        f_cache = return_cache(cf,x)
        cache2 = (cache2...,(cell_f_cache,f_cache,cell_f,fi))
      end

      return cache1,cache2
    end

    function Arrays.return_cache(f::$T,x::Point)
      trian = get_triangulation(first(f))
      flag = all(get_triangulation(fi) === trian for fi in f)
      if all(get_triangulation(fi) === trian for fi in f)
        cache = return_cache(Interpolable(f),x)
      else
        cache = ()
        for fi in f
          cachei = return_cache(Interpolable(fi),x)
          cache = (cache...,cachei)
        end
      end
      return flag,cache
    end

    function Arrays.evaluate!(c,f::$T,x::Point)
      flag,cache = c
      evals = []
      if flag
        cache1,cache2 = cache
        cell = CellData._point_to_cell!(cache1,x)
        @check length(cache2) == num_fields(f) "Wrong cache"
        for (fi,ci2) in zip(f,cache2)
          cell_f_cache,f_cache,cell_f,f₀ = ci2
          @check fi === f₀ "Wrong cache"
          cf = getindex!(cell_f_cache,cell_f,cell)
          fx = evaluate!(f_cache,cf,x)
          push!(evals,fx)
        end
      else
        for (fi,ci) in zip(f,cache)
          fx = evaluate!(ci,fi,x)
          push!(evals,fx)
        end
      end
      ArrayBlock(evals,fill(true,size(evals)))
    end

    function Arrays.evaluate!(c,f::$T,point_to_x::AbstractVector{<:Point})
      flag,cache = c
      evals = []
      if flag
        cache1,cache2 = cache
        @check length(cache2) == num_fields(f) "Wrong cache"
        _,_,_,_,_,cell_map,_ = cache1
        ncells = length(cell_map)
        x_to_cell(x) = CellData._point_to_cell!(cache1,x)
        point_to_cell = map(x_to_cell,point_to_x)
        cell_to_points,point_to_lpoint = make_inverse_table(point_to_cell,ncells)
        cell_to_xs = lazy_map(Broadcasting(Reindex(point_to_x)),cell_to_points)
        for (fi,ci2) in zip(f,cache2)
          f₀ = last(ci2)
          @check fi === f₀ "Wrong cache"
          cell_to_f = get_array(fi)
          cell_to_fxs = lazy_map(evaluate,cell_to_f,cell_to_xs)
          point_to_fxs = lazy_map(Reindex(cell_to_fxs),point_to_cell)
          point_to_fx = lazy_map(getindex,point_to_fxs,point_to_lpoint)
          push!(evals,collect(point_to_fx))
        end
      else
        for (fi,ci) in zip(f,cache)
          fx = evaluate!(ci,fi,point_to_x)
          push!(evals,fx)
        end
      end
      ArrayBlock(evals,fill(true,size(evals)))
    end
  end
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

dimension(x::EvaluationPoints{D}) where D = D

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

function NodalPoints(V::SingleFieldFESpace)
  points = get_free_and_dirichlet_dof_coordinates(V)
  NodalPoints(vcat(points...))
end

# _get_dof_nodes(V::FESpaceWithLinearConstraints) = _get_dof_nodes(V.space)
# _get_dof_nodes(V::AbstractTrialFESpace) = _get_dof_nodes(get_fe_space(V))

# function _get_dof_nodes(V::SingleFieldFESpace)
#   celldofs = get_fe_dof_basis(V)
#   cellbasis = get_data(celldofs)
#   cellnodes = get_data(change_domain(get_cell_dof_points(celldofs),PhysicalDomain()))
#   cellids = get_cell_dof_ids(V)
#   nodes = eltype(eltype(cellnodes))[]
#   touched = Set{Int}()
#   for cell in eachindex(cellids)
#     basis = cellbasis[cell]
#     x = cellnodes[cell]
#     for (i,dof) in enumerate(cellids[cell])
#       # the DoF of the first component identifies the node
#       (basis.dof_to_comp[i] != 1 || dof in touched) && continue
#       push!(touched,dof)
#       push!(nodes,x[basis.dof_to_node[i]])
#     end
#   end
#   return nodes
# end

EvaluationPoints(x::AbstractVector{<:Point}) = NodalPoints(x)

# evaluating a CellField at arbitrary points requires a cell search
interp(a::CellField,x::NodalPoints) = get_interp(a(x.points))
interp(a::Function,x::NodalPoints) = get_interp(lazy_map(Broadcasting(a),x.points))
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
function CellData.get_cell_coordinates(x::CellPoints)
  get_data(change_domain(x.cellpoint,PhysicalDomain()))
end

interp(a::CellField,x::CellPoints) = get_interp(a(x.cellpoint))
interp(a::Function,x::CellPoints) = get_interp(lazy_map(Broadcasting(a),get_cell_coordinates(x)))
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

# convert to dataset

function dataset(x::EvaluationPoints{D};K=1) where D
  points = get_points(x)
  N = length(points)
  data = zeros(TData,D,N,K)
  @inbounds for (i,p) in enumerate(points)
    for k in 1:K
      for d in 1:D
        data[d,i,k] = p.data[d]
      end
    end
  end
  return data
end

function dataset(a::AbstractArray{T}) where T
  @notimplementedif !isbitstype(T)
  return reshape(TData.(a),1,size(a,1),size(a,2))
end

function dataset(a::AbstractArray{<:Point{D}}) where D
  data = zeros(TData,D,size(a,1),size(a,2))
  @inbounds for k in axes(a,2), i in axes(a,1)
    aik = a[i,k]
    for d in 1:D
      data[d,i,k] = aik.data[d]
    end
  end
  return data
end

# for feature bundles

# it may be that the evaluated features have isbits or Point eltypes
function dataset(a::Tuple{Vararg{AbstractArray}})
  N = size(first(a),1)
  K = size(first(a),2)
  offsets = zeros(Int16,1+length(a))
  @inbounds for (j,aj) in enumerate(a)
    @check size(aj,1) == N "All bundle functions must share the same number of points and parameters"
    @check size(aj,2) == K "All bundle functions must share the same number of points and parameters"
    T = eltype(aj)
    offsets[j+1] = num_indep_components(T)
  end
  length_to_ptrs!(offsets)
  D = offsets[end]-1
  data = zeros(TData,D,N,K)
  @inbounds for (j,aj) in enumerate(a)
    pini = offsets[j]
    pend = offsets[j+1]-1
    for k in 1:K, i in 1:N
      aj_ik = aj[i,k]
      for (lp,p) in enumerate(pini:pend)
        data[p,i,k] = _component(aj_ik,lp)
      end
    end
  end
  return data
end

dataset(a::ArrayBlock) = vcat(map(dataset,a.array)...)

# utils

get_interp(a) = @abstractmethod
get_interp(a::AbstractArray) = a

function get_interp(a::ArrayBlock)
  @notimplementedif !all(a.touched)
  array = map(get_interp,a.array)
  ArrayBlock(array,a.touched)
end

function get_interp(a::AbstractArray{A}) where {T<:Number,A<:ParamBlock{T}}
  item = first(a)
  len = length(a)
  plen = param_length(item)
  m = Matrix{T}(undef,len,plen)
  for (i,ai) in enumerate(a)
    for j in 1:plen
      m[i,j] = param_getindex(ai,j)
    end
  end
  return m
end

function get_interp(a::LazyArray{G,T}) where {G,T<:Number}
  cache = array_cache(a)
  len = length(a)
  v = Vector{T}(undef,len)
  for j in eachindex(a)
    v[j] = getindex!(cache,a,j)
  end
  return v
end

function get_interp(a::LazyArray{G,A}) where {G,T<:Number,A<:ParamBlock{T}}
  cache = array_cache(a)
  item = getindex!(cache,a,1)
  len = length(a)
  plen = param_length(item)
  m = Matrix{T}(undef,len,plen)
  for i in eachindex(a)
    ai = getindex!(cache,a,i)
    for j in 1:plen
      m[i,j] = param_getindex(ai,j)
    end
  end
  return m
end

function get_interp(a::AbstractArray{A}) where {T<:Number,V<:AbstractVector{T},A<:ParamBlock{V}}
  item = first(a)
  item1 = testitem(item)
  len = length(a)
  plen = param_length(item)
  llen = length(item1)
  m = Matrix{T}(undef,len*llen,plen)
  for (i,ai) in enumerate(a)
    for j in 1:plen
      aij = param_getindex(ai,j)
      @check length(aij) == llen "All param blocks must have the same length"
      for k in 1:llen
        m[(i-1)*llen+k,j] = aij[k]
      end
    end
  end
  return m
end

function get_interp(a::LazyArray{G,V}) where {G,T<:Number,V<:AbstractVector{T}}
  cache = array_cache(a)
  lengs = map(length,a)
  v = Vector{T}(undef,sum(lengs))
  count = 0
  for j in eachindex(a)
    aj = getindex!(cache,a,j)
    lj = length(aj)
    for p in 1:lj
      v[count+p] = aj[p]
    end
    count += lj
  end
  return v
end

function get_interp(a::LazyArray{G,A}) where {G,T<:Number,V<:AbstractVector{T},A<:ParamBlock{V}}
  cache = array_cache(a)
  item = getindex!(cache,a,1)
  item1 = testitem(item)
  len = length(a)
  plen = param_length(item)
  llen = length(item1)
  m = Matrix{T}(undef,len*llen,plen)
  for i in eachindex(a)
    ai = getindex!(cache,a,i)
    for j in 1:plen
      aij = param_getindex(ai,j)
      @check length(aij) == llen "All param blocks must have the same length"
      for k in 1:llen
        m[(i-1)*llen+k,j] = aij[k]
      end
    end
  end
  return m
end

function get_interp(a::LazyArray{G,V}) where {G,T<:Number,A<:ParamBlock{T},V<:AbstractVector{A}}
  cache = array_cache(a)
  item = getindex!(cache,a,1)
  item1 = testitem(item)
  len = sum(length,a)
  plen = param_length(item1)
  m = Matrix{T}(undef,len,plen)
  count = 0
  for i in eachindex(a)
    ai = getindex!(cache,a,i)
    for aik in ai
      count += 1
      for j in 1:plen
        m[count,j] = param_getindex(aik,j)
      end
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

_num_comps(a) = num_indep_components(_dof_type(a))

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