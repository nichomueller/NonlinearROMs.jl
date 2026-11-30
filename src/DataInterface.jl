struct Sampler{A<:Union{AbstractVector,Colon}}
  strategy::A
end

Sampler() = Sampler(:)

sample(s::Sampler,data::AbstractData) = view(data,:,s.strategy,:)

function sample(s::Sampler,a::TwoStageBuckets)
  TwoStageBuckets(
    sample(s,a.first_stage),
    sample(s,a.second_stage),
    a.num_clusters
  )
end

struct FeatureBundle{N,T<:NTuple{N,AbstractParamFunction}}
  bundle::T
end

function num_samples(a::FeatureBundle)
  dict = OrderedDict{UInt,AbstractRealisation}()
  for f in a.bundle
    μ = get_params(f)
    dict[hash(μ)] = μ
  end
  np = 0
  for μ in values(dict)
    np += num_params(μ)
  end
  return np
end

num_samples(a::ParamFEFunction) = param_length(a)
num_samples(a::TransientParamFESolution) = num_params(a.odesol.r)

struct DataFormatter{A,B,C,D,E<:NormStyle}
  pass_coords::Val{A}
  pass_features::Val{B}
  pass_new_data::Val{C}
  sampler::Sampler{D}
  norm_style::E
  shared_coords::Bool
end

function DataFormatter(
  pass_coords::Val{A},
  pass_features::Val{B},
  pass_new_data::Val{C},
  sampler::Sampler{D},
  norm_style::E
  ) where {A,B,C,D,E<:NormStyle}

  DataFormatter(pass_coords,pass_features,pass_new_data,sampler,norm_style,false)
end

function DataFormatter(;
  pass_coords=Val{true}(),
  pass_features=Val{true}(),
  pass_new_data=Val{false}(),
  sampler=Sampler(),
  norm_style=NormStyle(),
  shared_coords::Bool=false
  )

  DataFormatter(pass_coords,pass_features,pass_new_data,sampler,norm_style,shared_coords)
end

# Constructors for the 3 formulations of Kovachki et al. (Sec. 3, Eqs. 7, 8, 9):
# Eq. (7): κ(x, y) -- pass `shared_coords=true` to enable the K=1 fast path when coordinates are shared across samples
function SpatialKernelFormatter(;shared_coords::Bool=false,kwargs...)
  DataFormatter(;pass_coords=Val(true),pass_features=Val(false),pass_new_data=Val(false),shared_coords,kwargs...)
end

# Eq. (8): κ(x, y, a(x), a(y))
function FeatureKernelFormatter(;kwargs...)
  DataFormatter(;pass_coords=Val(true),pass_features=Val(true),pass_new_data=Val(false),kwargs...)
end

# Eq. (9): κ(x, y, v(x), v(y))
function StateKernelFormatter(;kwargs...)
  DataFormatter(;pass_coords=Val(true),pass_features=Val(false),pass_new_data=Val(true),kwargs...)
end

# Combined: κ(x, y, a(x), a(y), v(x), v(y))
function FullKernelFormatter(;kwargs...)
  DataFormatter(;pass_coords=Val(true),pass_features=Val(true),pass_new_data=Val(true),kwargs...)
end

# input
function fetch_data(::DataFormatter{false,false},(coords,features)::NamedTuple)
  @notimplemented "Wait ... no input?"
end

# input
function fetch_data(d::DataFormatter{true,false},(coords,features)::NamedTuple)
  (
    coords = sample(d.sampler,coords),
    features = nothing
  )
end

# input
function fetch_data(d::DataFormatter{false,true},(coords,features)::NamedTuple)
  (
    coords = nothing,
    features = sample(d.sampler,features)
  )
end

# input
function fetch_data(d::DataFormatter{true,true},(coords,features)::NamedTuple)
  (
    coords = sample(d.sampler,coords),
    features = sample(d.sampler,features)
  )
end

# output 
function fetch_data(d::DataFormatter,values::AbstractData)
  sample(d.sampler,values)
end

# output
function fetch_data(d::DataFormatter,values::TwoStageBuckets)
  TwoStageBuckets(
    fetch_data(d,values.first_stage),
    fetch_data(d,values.second_stage),
    values.num_clusters
  )
end

function fetch_stats(d::DataFormatter,data)
  Normalisation(d.norm_style,data)
end

function merge_data(d::DataFormatter,(coords,features)::NamedTuple)
  _merge_data(coords,features)
end

function merge_data(::DataFormatter{A,B,C},fixed_data,new_data,coord_dims::Int=0) where {A,B,C}
  base = if coord_dims > 0 && size(fixed_data,1) > coord_dims
    if A && B
      fixed_data
    elseif A && !B
      view(fixed_data,1:coord_dims,:,:)
    elseif !A && B
      view(fixed_data,(coord_dims+1):size(fixed_data,1),:,:)
    else
      nothing
    end
  else
    (A || B) ? fixed_data : nothing
  end
  C ? _merge_data(base,new_data) : base
end

# utils

_merge_data(a,b) = @abstractmethod
_merge_data(a::Nothing,b::Nothing) = nothing
_merge_data(a::Nothing,b) = b
_merge_data(a,b::Nothing) = a
_merge_data(a::AbstractData,b::AbstractData) = cat(a,b;dims=1)

function _merge_data(a::AbstractData,b::TwoStageBuckets)
  TwoStageBuckets(
    _merge_data(a,b.first_stage),
    _merge_data(a,b.second_stage),
    b.num_clusters
  )
end

_get_range(::Nothing,::Int) = Colon()
_get_range(l_to_sample_offset::AbstractVector,l::Int) = l_to_sample_offset[l]:(l_to_sample_offset[l+1]-1)

# samples are stored cluster by cluster: cluster c spans (c-1)*Δ+1:c*Δ on axis 3
function _get_clusters(a::AbstractData,r::UnitRange{Int},nc::Int)
  K = num_samples(a)
  @check K % nc == 0 "Number of samples must be divisible by the number of clusters"
  Δ = K ÷ nc
  inds = (first(r)-1)*Δ+1:last(r)*Δ
  view(a,:,:,inds)
end