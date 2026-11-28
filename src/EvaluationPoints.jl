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

abstract type EvaluationPoints{D} end

EvaluationPoints(args...) = @abstractmethod

function discretise(a,x::EvaluationPoints)
  vals = interp(a,x)
  dataset(vals)
end

interp(a,x::EvaluationPoints) = @abstractmethod

struct NodalPoints{D,A<:AbstractVector{<:Point{D}}} <: EvaluationPoints{D}
  points::A
end

function EvaluationPoints(points::AbstractVector{<:Point})
  NodalPoints(points)
end

for f in (:EvaluationPoints,:NodalPoints)
  @eval begin
    function $f(x::AbstractArray{T,D}) where {T,D}
      msg = """
      Unsupported type of points. EvaluationPoints can only be constructed from a vector 
      of Point objects or an array of coordinates with isbits eltype. 
      """
      isbits(T) || @notimplemented msg
      points = map(Point,eachslice(x,dims=1))
      NodalPoints(points)
    end
  end
end

function NodalPoints(a::Grid)
  points = get_node_coordinates(a)
  NodalPoints(points)
end

interp(a::CellField,x::NodalPoints) = a(x.points)
interp(a::Function,x::NodalPoints) = map(x -> a(x),x.points)

struct CellPoints{D,A<:AbstractVector{<:AbstractVector{<:Point{D}}}} <: EvaluationPoints{D}
  cellpoints::A
end

for f in (:EvaluationPoints,:CellPoints), T in (:Grid,:CellDatum,:Measure)
  @eval begin
    function $f(a::$T)
      x = get_cell_points(a)
      CellPoints(get_data(x))
    end
  end
end

interp(a::CellField,x::CellPoints) = collect1d(lazy_map(evaluate,get_data(a),x.cellpoints))
interp(a::Function,x::CellPoints) = collect1d(lazy_map(x -> a(x),x.cellpoints))

struct CellDofs{D,A<:CellDof} <: EvaluationPoints{D}
  celldofs::A
  cellnode_ids::B
  function CellDofs(celldofs_ref::CellDof,cellnode_ids::B) where B
    celldofs_phys = change_domain(celldofs_ref,PhysicalDomain())
    D = _get_dim(testitem(get_data(celldofs_phys)))
    A = typeof(celldofs_phys)
    new{D,A,B}(celldofs_phys,cellnode_ids)
  end
end

function interp(a::CellField,x::CellDofs)
  cell_to_vals = a(x.celldofs)
  points_to_vals = lazy_map(Broadcasting(Reindex(x.cellnode_ids)),get_data(cell_to_vals))
  collect1d(points_to_vals)
end

function interp(a::Function,x::CellDofs)
  trian = get_triangulation(x.celldofs)
  cf = CellField(a,trian,DomainStyle(x.celldofs))
  interp(cf,x)
end

function EvaluationPoints(V::FESpace)
  celldofs = get_fe_dof_basis(V)
  dof_basis = testitem(get_data(celldofs))
  isnodal = _is_nodal_dof(dof_basis)
  if isnodal
    NodalPoints(get_triangulation(V))
  else
    cellnode_ids = get_cell_node_ids(V)
    CellDofs(celldofs,cellnode_ids)
  end
end

# convert to dataset 

function dataset()
  
end

# utils

function get_cell_node_ids(a)
  get_cell_node_ids(get_triangulation(a))
end

function get_cell_node_ids(trian::Grid)
  cell_map = get_cell_map(trian)
  cell_reffe = get_cell_reffe(trian)
  ctype_reffe,cell_ctype = compress_cell_data(cell_reffe)

  ctype_ref_dof_basis = map(get_dof_basis,ctype_reffe)
  ctype_ref_nodes = map(i->i.nodes,ctype_ref_dof_basis)
  cell_ref_nodes = expand_cell_data(ctype_ref_nodes,cell_ctype)
  lazy_map(evaluate,cell_map,cell_ref_nodes)
end

_get_dim(x::AbstractArray{<:Point{D}}) where D = D
_get_dim(basis::AbstractArray{<:Dof}) = _get_dim(get_nodes(basis))

_is_nodal_dof(basis::AbstractArray{T}) where T = T <: PointValue