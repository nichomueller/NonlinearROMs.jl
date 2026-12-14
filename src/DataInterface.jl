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

abstract type DataTransformation end

"""
    abstract type DataAugmentation <: DataTransformation end

Base type for input-augmentation strategies applied to training data before feeding
into the reservoir.  Concrete subtypes: [`NoAugmentation`](@ref), `ScaledAugmentation`.
"""
abstract type DataAugmentation <: DataTransformation end

augment(::DataAugmentation,::AbstractData) = @abstractmethod

"""
    struct NoAugmentation <: DataAugmentation end

Identity augmentation: returns the input unchanged.
"""
struct NoAugmentation <: DataAugmentation end

DataAugmentation(args...) = NoAugmentation()
DataAugmentation(::Nothing) = NoAugmentation()

augment(::NoAugmentation,x::AbstractData) = x

struct ScaledAugmentation{N,T<:Real} <: DataAugmentation
  scales::NTuple{N,T}
end

DataAugmentation(scales::Tuple{Vararg{Real}}) = ScaledAugmentation(scales)
DataAugmentation(scale::Real,args::Real...) = ScaledAugmentation((scale,args...))
DataAugmentation(scales::AbstractVector) = DataAugmentation((scales...))
DataAugmentation(scale::Real) = ScaledAugmentation((scale,))

function augment(da::ScaledAugmentation,x::AbstractData)
  T = eltype(x)
  D,N,K = size(x)
  cache = zeros(T,D,1+length(da.scales),K)
  @views cache[:,1:N,:] .= x
  @inbounds for (i,γ) in enumerate(da.scales)
    @views cache[:,i*N+1:(i+1)*N,:] .= γ .* x
  end
  cache
end

"""
    abstract type DataRegularisation <: DataTransformation end

Base type for data-regularisation strategies (e.g. additive noise) applied to
training inputs.  Concrete subtypes: [`NoRegularisation`](@ref),
`AdditiveNoiseRegularisation`.
"""
abstract type DataRegularisation <: DataTransformation end

regularise(::DataRegularisation,::AbstractData) = @abstractmethod

"""
    struct NoRegularisation <: DataRegularisation end

Identity regularisation: returns the input unchanged.
"""
struct NoRegularisation <: DataRegularisation end

DataRegularisation(args...) = NoRegularisation()
DataRegularisation(::Nothing) = NoRegularisation()

regularise(::NoRegularisation,x::AbstractData) = x

struct AdditiveNoiseRegularisation <: DataRegularisation
  noise_level::Real
  sigma::Vector{<:Real}
end

function DataRegularisation(mat::AbstractData,gamma=0.03)
  sigma = vec(mean(std(mat,dims=2),dims=3))
  AdditiveNoiseRegularisation(gamma,sigma)
end

function regularise(dr::AdditiveNoiseRegularisation,x::AbstractData)
  c1 = similar(view(x,:,:,1))
  c2 = similar(x)
  @inbounds @views for k in axes(x,3)
    randn!(c1)
    for i in axes(c1,1)
      rmul!(c1[i,:],dr.noise_level*dr.sigma[i])
    end
    @. c2[:,:,k] = x[:,:,k] + c1
  end
  c2
end

"""
    struct FeatureBundle{T<:Tuple}
      bundle::T
    end
"""
struct FeatureBundle{T<:Tuple}
  bundle::T
end

function num_samples(a::FeatureBundle{<:Tuple{Vararg{AbstractParamFunction}}})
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

struct TimeData{T,A<:AbstractData{T},B<:Dims} <: AbstractData{T}
  data::A
  usize::B
  function TimeData(data::A,usize::B) where {T,A<:AbstractData{T},B<:Dims}
    @check length(usize) == 4 
    @check length(data) == prod(usize)
    new{T,A,B}(data,usize)
  end
end

Base.IndexStyle(::Type{<:TimeData}) = IndexLinear()
Base.size(a::TimeData) = size(a.data)
Base.getindex(a::TimeData,i::Int) = getindex(a.data,i)

unroll(a::TimeData) = reshape(a.data,a.usize)

"""
    struct RolloutData{A,B<:AbstractVector,C<:Union{Tuple,AbstractVector}}
      data::A
      times::B
      steps::C
    end

    RolloutData(data,times,step=2)

Temporal-bundling layout (Brandstetter et al.) of transient `data` (a
[`FeatureBundle`](@ref) of transient `ParamFunction`s, or a
`TransientParamFESolution`) for an autoregressive neural operator. `steps` are
pointers into `times` (indices, not time values) cutting them into `nc` disjoint
clusters of `step` consecutive times, `steps[c]:steps[c+1]-1`; each cluster is
split into two halves (stages) of `step÷2` time slots each. A trailing incomplete
cluster is dropped, with a warning.

Discretised on [`EvaluationPoints`](@ref) (see [`discretise`](@ref)), `RolloutData`
produces [`TwoStageBuckets`](@ref): the time slots of a stage are stacked along
the channel axis (slot-major), and the samples are ordered cluster by cluster,
sample `(c-1)*np+ip` holding cluster `c` of parameter `ip`.
"""
struct RolloutData{A,B<:AbstractVector,C<:Union{Tuple,AbstractVector}}
  data::A
  times::B
  steps::C
end

function RolloutData(data,times::AbstractVector,step::Int=2)
  @check step % 2 == 0 "Step must be even"
  steps = fill(step,length(times)÷step)
  pushfirst!(steps,0)
  length_to_ptrs!(steps)
  last(steps)-1 != length(times) && @warn "Removing $((times[last(steps)],times[end])) from rollout: incomplete cluster"
  RolloutData(data,times[1:steps[end]-1],steps)
end

function RolloutData(data::TransientParamFESolution,step::Int=2)
  times = get_times(data.odesol.r)
  RolloutData(data,times,step)
end

num_clusters(a::RolloutData) = length(a.steps)-1
cluster_size(a::RolloutData) = div(length(a.times),num_clusters(a))
stage_size(a::RolloutData) = div(cluster_size(a),2)
# index in a.times of the s-th slot of the k-th stage (k = 1,2) of cluster c
stage_time(a::RolloutData,c::Int,k::Int,s::Int) = a.steps[c] + (k-1)*stage_size(a) + s - 1
num_samples(a::RolloutData) = num_samples(a.data)*num_clusters(a)

function split_stages(data::AbstractData,a::RolloutData)
  D,N,TK = size(data)
  nc = num_clusters(a)
  np = num_samples(a.data)
  csize = cluster_size(a)
  ssize = stage_size(a)
  @check TK == nc*csize*np "Data's third axis ($TK) must equal num_clusters*cluster_size*num_samples ($(nc*csize*np))"
  data1 = similar(data,(D*ssize,N,nc*np))
  data2 = similar(data,(D*ssize,N,nc*np))
  @inbounds @views for c in 1:nc, s in 1:ssize
    out = (c-1)*np+1:c*np
    cstart = (c-1)*csize*np
    loc1 = (cstart+(s-1)*np+1):(cstart+s*np)
    loc2 = (cstart+(ssize+s-1)*np+1):(cstart+(ssize+s)*np)
    data1[(s-1)*D+1:s*D,:,out] = data[:,:,loc1]
    data2[(s-1)*D+1:s*D,:,out] = data[:,:,loc2]
  end
  return data1,data2
end

function split_stages(data::AbstractVector{<:AbstractData},a::RolloutData)
  D,N,K = size(testitem(data))
  ids1,ids2 = map(Iterators.product(1:stage_size(a),1:num_clusters(a))) do (s,c)
    stage_time(a,c,1,s),stage_time(a,c,2,s)
  end |> tuple_of_arrays
  data1 = similar(testitem(data),(D*stage_size(a),N,num_samples(a)))
  data2 = similar(testitem(data),(D*stage_size(a),N,num_samples(a)))
  @inbounds @views for c in 1:num_clusters(a), s in 1:stage_size(a)
    out = (c-1)*K+1:c*K
    data1[(s-1)*D+1:s*D,:,out] = data[ids1[s,c]]
    data2[(s-1)*D+1:s*D,:,out] = data[ids2[s,c]]
  end
  return data1,data2
end

struct DataFormatter{A,B,C,D,E<:NormalisationStyle,F<:DataAugmentation,G<:DataRegularisation}
  pass_coords::Val{A}
  pass_features::Val{B}
  pass_new_data::Val{C}
  sampler::Sampler{D}
  norm_style::E
  augmentation::F
  regularisation::G
end

function DataFormatter(;
  pass_coords=Val{true}(),
  pass_features=Val{true}(),
  pass_new_data=Val{false}(),
  sampler=Sampler(),
  norm_style=NormalisationStyle(),
  augmentation=DataAugmentation(),
  regularisation=DataRegularisation()
  )

  DataFormatter(
    pass_coords,
    pass_features,
    pass_new_data,
    sampler,
    norm_style,
    augmentation,
    regularisation
  )
end

# Constructors for the 3 formulations of Kovachki et al. (Sec. 3, Eqs. 7, 8, 9)

# Eq. (7): κ(x, y)
function SpatialKernelFormatter(;kwargs...)
  DataFormatter(;pass_coords=Val(true),pass_features=Val(false),pass_new_data=Val(false),kwargs...)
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

function fetch_data(d::DataFormatter,args...)
  tdata = transform_data(d,args...)
  data = _fetch_data(d,tdata)
  copy_data(data)
end

copy_data(data) = copy(data)

function copy_data(data::NamedTuple)
  nt = NamedTuple()
  for (k,v) in pairs(data)
    nt = merge(nt,(k => copy(v),))
  end
  return nt
end

# input
function _fetch_data(::DataFormatter{false,false},(coords,features)::NamedTuple)
  @notimplemented "Wait ... no input?"
end

# input
function _fetch_data(d::DataFormatter{true,false},(coords,features)::NamedTuple)
  (
    coords = sample(d.sampler,coords),
    features = nothing
  )
end

# input
function _fetch_data(d::DataFormatter{false,true},(coords,features)::NamedTuple)
  (
    coords = nothing,
    features = sample(d.sampler,features)
  )
end

# input
function _fetch_data(d::DataFormatter{true,true},(coords,features)::NamedTuple)
  (
    coords = sample(d.sampler,coords),
    features = sample(d.sampler,features)
  )
end

# output 
function _fetch_data(d::DataFormatter,values::AbstractData)
  sample(d.sampler,values)
end

# output
function _fetch_data(d::DataFormatter,values::TwoStageBuckets)
  TwoStageBuckets(
    fetch_data(d,values.first_stage),
    fetch_data(d,values.second_stage),
    values.num_clusters
  )
end

function transform_data(d::DataFormatter,(coords,features)::NamedTuple)
  (
    coords = transform_data(d,coords),
    features = transform_data(d,features)
  )
end

function transform_data(d::DataFormatter,values::AbstractData)
  vaug = augment(d.augmentation,values)
  regularise(d.regularisation,vaug)
end

function transform_data(d::DataFormatter,values::TwoStageBuckets)
  TwoStageBuckets(
    transform_data(d,values.first_stage),
    transform_data(d,values.second_stage),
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