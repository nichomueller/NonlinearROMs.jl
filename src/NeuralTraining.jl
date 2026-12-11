const CDEV = Lux.cpu_device()
const XDEV = Lux.reactant_device(;force=true)

function build_lux_chain(layers::Tuple,activation)
  l = ()
  for i in 2:(length(layers)-1)
    l = (l...,Lux.Dense(layers[i-1] => layers[i],activation))
  end
  Lux.Chain(l...,Lux.Dense(layers[end-1] => layers[end]))
end

build_model(::NeuralModel,args...) = @abstractmethod

_coord_dims(::KernelStyle) = 0
_coord_dims(style::IntegralStyle) = dimension(style.measure)

function build_kernel_neural_layer(
  style::IntegralStyle,
  formatter::DataFormatter,
  fixed_dims::Int,in_dims::Int,out_dims::Int,
  kernel_layers::Tuple,
  channel_wise::Bool,
  activation,
  kernel_activation
  )

  c_dims = _coord_dims(style)
  inner_dims = _get_inner_dims(style,formatter,fixed_dims,in_dims,c_dims)
  k_out = (channel_wise && in_dims == out_dims) ? out_dims : out_dims*in_dims
  inner = build_lux_chain((inner_dims,kernel_layers...,k_out),kernel_activation)
  kernel = IntegralKernel(inner,style.measure,formatter,c_dims)
  KernelNeuralLayer(kernel,in_dims,out_dims,activation)
end

function build_kernel_neural_layer(
  style::FourierStyle,
  formatter::DataFormatter,
  fixed_dims::Int,in_dims::Int,out_dims::Int,
  kernel_layers::Tuple,
  channel_wise::Bool,
  activation,
  kernel_activation
  )

  inner_dims = _get_inner_dims(style,formatter,fixed_dims,in_dims,0)
  kernel = FourierKernel(inner_dims,out_dims,style.truncation)
  KernelNeuralLayer(kernel,in_dims,out_dims,activation)
end

function build_kernel_network(in_dims,out_dims::Tuple{},activation)
  Lux.Dense(in_dims => out_dims)
end

function build_kernel_network(in_dims,out_dims,layers::Tuple,activation)
  build_lux_chain((in_dims,layers...,out_dims),activation)
end

function build_model(model::KernelNeuralModel,(inputs,outputs))
  in_dims = _in_dims(inputs,outputs)
  out_dims = dimension(outputs)
  widths = (in_dims,model.hidden_layers...,out_dims)
  lift = Lux.Dense(widths[1] => widths[2],model.activation)
  klayers = ntuple(
    i -> build_kernel_neural_layer(
      model.style,
      model.formatter,
      in_dims,
      widths[i+1],
      widths[i+2],
      model.kernel_layers,
      model.channel_wise,
      model.activation,
      model.kernel_activation
    ),
    length(widths)-3
  )
  last_h = widths[end-1]
  project = build_lux_chain((last_h,last_h,out_dims),model.activation)
  Lux.Chain(Lift(lift),klayers...,Project(project))
end

function build_model(model::NOMAD,(inputs,outputs))
  Lux.Chain(
    # Apply approximator to 'u', pass 'y' untouched, and concatenate them (vcat)
    Lux.Parallel(
      vcat;
      approximator = build_lux_chain(model.approximator_layers,model.activation),
      y_pass_through = Lux.NoOpLayer()
    ),
    # Pass the concatenated vector [approximator(u); y] to the decoder
    build_lux_chain(model.decoder_layers,model.activation)
  )
end

function build_model(model::MultiLayerPerceptron,(inputs,outputs))
  in_dims = _in_dims(inputs,outputs)
  out_dims = dimension(outputs)
  build_lux_chain((in_dims,model.hidden_layers...,out_dims),model.activation)
end

function to_device_loss(loss)
  loss
end

function to_device_loss(loss::ProjectionEnergyLoss)
  meta = loss.metadata
  dev_meta = LossCache(meta.rows |> XDEV,meta.cols |> XDEV,meta.vals |> XDEV)
  ProjectionLoss(loss.loss_projection,loss.neural_loss_projection,dev_meta)
end

# the parametric norm values stay on the host: each batch selects (and moves to the
# device) the values of its own samples, see `train_model!`
function to_device_loss(loss::ParamProjectionEnergyLoss)
  meta = loss.metadata
  dev_meta = LossCache(meta.rows |> XDEV,meta.cols |> XDEV,meta.vals)
  ProjectionLoss(loss.loss_projection,loss.neural_loss_projection,dev_meta)
end

function train!(solver::NeuralSolver,train_state,dataloader,stats)
  lr_scheduler = get_scheduler(solver)
  loss = to_device_loss(get_loss(solver))
  logger = get_logger(solver)
  to_device_batch((x_batch,y_batch)) = (x_batch |> XDEV,y_batch |> XDEV)
  train_model!(train_state,dataloader,stats,lr_scheduler,loss,to_device_batch;logger)
end

function train!(solver::RolloutNeuralSolver,train_state,dataloader,stats)
  lr_scheduler = get_scheduler(solver)
  loss = to_device_loss(get_loss(solver))
  logger = get_logger(solver)
  to_device_batch((x_batch,y_batch)) = (x_batch |> XDEV,y_batch |> XDEV)
  train_model!(
    train_state,dataloader,stats,lr_scheduler,loss,to_device_batch;
    logger,warmup_epochs=solver.warmup_epochs,λ=solver.λ
  )
end

function get_train_state(solver::NeuralSolver,data;rng=Random.default_rng(),seed=1234)
  Random.seed!(rng,seed)
  model = build_model(solver,data)
  opt = get_optimiser(solver)
  ps,st = Lux.setup(rng,model) |> XDEV
  Lux.Training.TrainState(model,ps,st,opt)
end

function get_data_loader(
  solver::NeuralSolver,
  data;
  rng=Random.default_rng(),
  shuffle=nothing,
  partial=false,
  kwargs...
  )

  batchsize = resolve_batch_size(solver,data)
  ns = num_samples(first(data))
  do_shuffle = isnothing(shuffle) ? (batchsize < ns) : shuffle
  if !partial && batchsize > 0 && ns % batchsize != 0 && !do_shuffle
    dropped = ns % batchsize
    @warn "Dropping the last $dropped of $ns samples every epoch because `partial=false` and `shuffle=false` (batchsize=$batchsize)."
  end
  ldata = get_loaded_data(get_loss(solver),data)
  MLUtils.DataLoader(ldata;batchsize,shuffle=do_shuffle,partial,rng,kwargs...)
end

# normalised point values of the targets → values compared with the prediction by `loss`
project_targets(loss,targets) = targets
project_targets(loss::ProjectionLoss,targets) = project(loss.loss_projection,targets)

function get_loaded_data(loss,data)
  input,output = data
  (input=input,output=project_targets(loss,output))
end

# the sample indices are batched (and shuffled) together with the inputs and the
# outputs, so that each batch knows which norm matrices it needs
function get_loaded_data(loss::ParamProjectionEnergyLoss,data)
  ns = num_samples(first(data))
  np = param_length(loss.metadata.vals)
  @check np == ns "the parametric norm has $np samples, but the data has $ns"
  input,output = data
  (input=input,output=project_targets(loss,output),index=collect(1:ns))
end

function get_data_loader(
  solver::RolloutNeuralSolver,
  data;
  rng=Random.default_rng(),
  shuffle=nothing,
  partial=false,
  kwargs...
  )

  batchsize = resolve_batch_size(solver,data)
  dloader_kwargs = isnothing(shuffle) ? kwargs : (;shuffle,kwargs...)
  AutoregressiveDataLoader(get_loss(solver),data;batchsize,partial,rng,dloader_kwargs...)
end

function train(solver::NeuralSolver,data,stats;rng=Random.default_rng(),seed=1234,kwargs...)
  train_state = get_train_state(solver,data;rng,seed)
  dataloader = get_data_loader(solver,data;rng,kwargs...)
  train!(solver,train_state,dataloader,stats)
end

"""
    train_model!(train_state,dataloader,stats,lr_scheduler,loss,to_device_batch;logger) -> NeuralOperator

Generic Lux/Reactant/Enzyme training loop shared by every architecture in this package.
`to_device_batch` maps one raw batch yielded by `dataloader` to whatever `loss` expects
as its data argument (already moved to `XDEV`) — DeepONet pairs each batch with a fixed
set of trunk query points, NOMAD's coordinates are already part of the per-row batch,
and a plain reconstruction network (AutoEncoder/AutoDecoder) just needs `(x,x)`. `loss`
defaults to `Lux.MSELoss()`; pass a custom `(model,ps,st,data) -> (loss,st,stats)`
function for anything else (e.g. a VAE's reconstruction+KL loss). `stats` is the
normalisation bundled into the returned [`NeuralOperator`](@ref).
"""
function train_model!(train_state,dataloader,stats,lr_scheduler,loss,to_device_batch;logger)
  init!(logger)

  # Pre-transfer a static full-batch tensor once to avoid per-epoch host-to-device copies
  is_shuffled = hasproperty(dataloader,:shuffle) && dataloader.shuffle
  single_batch_dev = (length(dataloader) == 1 && !is_shuffled) ? to_device_batch(first(dataloader)) : nothing

  Reactant.with_config(;dot_general_precision=Reactant.PrecisionConfig.HIGH) do
    for epoch in 1:logger.max_epochs
      local current_loss = zero(TData)

      if !isnothing(single_batch_dev)
        _,loss_val,_,train_state = Lux.Training.single_train_step!(
          Lux.AutoEnzyme(),
          loss,
          single_batch_dev,
          train_state;
          return_gradients=Val(false)
        )
        current_loss = TData(loss_val)
      else
        for raw_batch in dataloader
          batch_dev = to_device_batch(raw_batch)

          _,loss_val,_,train_state = Lux.Training.single_train_step!(
            Lux.AutoEnzyme(),
            loss,
            batch_dev,
            train_state;
            return_gradients=Val(false)
          )
          current_loss += TData(loss_val)
        end
        current_loss /= length(dataloader)
      end

      step_scheduler!(lr_scheduler,train_state.optimizer_state,epoch,current_loss;verbose=logger.verbose)

      update!(logger,epoch,current_loss)
    end
  end

  finalise!(logger)
  return NeuralOperator(train_state,stats)
end

function train_model!(
  train_state,dataloader,stats,lr_scheduler,loss::ParamProjectionEnergyLoss,
  to_device_batch;logger
  )

  # (x,y,index) → (x,y,w) on the device, w being the norm values of the batch's samples
  @unpack rows,cols,vals = loss.metadata
  vals = get_all_data(vals)
  # the compiled step only sees the sparsity pattern: the values come with the batch
  step_loss = ProjectionLoss(
    loss.loss_projection,
    loss.neural_loss_projection,
    BatchEnergyLossCache(rows,cols)
  )

  function to_device_param_batch((x_batch,y_batch,index))
    x_dev,y_dev = to_device_batch((x_batch,y_batch))
    @views w = reshape(permutedims(vals[:,index]),1,length(index),:) # (1,K,nnz)
    (x_dev,y_dev,TData.(w) |> XDEV)
  end

  init!(logger)

  # Pre-transfer a static full-batch tensor once to avoid per-epoch host-to-device copies
  is_shuffled = hasproperty(dataloader,:shuffle) && dataloader.shuffle
  single_batch_dev = (length(dataloader) == 1 && !is_shuffled) ? to_device_param_batch(first(dataloader)) : nothing

  Reactant.with_config(;dot_general_precision=Reactant.PrecisionConfig.HIGH) do
    for epoch in 1:logger.max_epochs
      local current_loss = zero(TData)

      if !isnothing(single_batch_dev)
        _,loss_val,_,train_state = Lux.Training.single_train_step!(
          Lux.AutoEnzyme(),
          step_loss,
          single_batch_dev,
          train_state;
          return_gradients=Val(false)
        )
        current_loss = TData(loss_val)
      else
        for raw_batch in dataloader
          batch_dev = to_device_param_batch(raw_batch)

          _,loss_val,_,train_state = Lux.Training.single_train_step!(
            Lux.AutoEnzyme(),
            step_loss,
            batch_dev,
            train_state;
            return_gradients=Val(false)
          )
          current_loss += TData(loss_val)
        end
        current_loss /= length(dataloader)
      end

      step_scheduler!(lr_scheduler,train_state.optimizer_state,epoch,current_loss;verbose=logger.verbose)

      update!(logger,epoch,current_loss)
    end
  end

  finalise!(logger)
  return NeuralOperator(train_state,stats)
end

# rollout 

# the pushforward data holds (nc-1)/nc of the one-step samples: its batch size is
# scaled so that both loaders yield (at least) the same number of batches, to be
# zipped in the training loop. partial=false keeps every batch the same shape, so
# each step is compiled once
function AutoregressiveDataLoader(loss,(input,output);batchsize,partial=false,kwargs...)
  one_step_data,pushforward_data = rollout_data(input,output)
  # only the targets are projected: the states fed back as inputs stay point values
  proj_output(data) = merge(data,(output=project_targets(loss,data.output),))
  one_step_data = proj_output(one_step_data)
  pushforward_data = proj_output(pushforward_data)
  one_step = MLUtils.DataLoader(one_step_data;batchsize,partial,kwargs...)
  nb = length(one_step)
  pf_batchsize = max(1,fld(MLUtils.numobs(pushforward_data),nb))
  pushforward = MLUtils.DataLoader(pushforward_data;batchsize=pf_batchsize,partial,kwargs...)
  (one_step=one_step,pushforward=pushforward)
end

function rollout_data(input::TwoStageBuckets,output::TwoStageBuckets)
  nc = input.num_clusters
  @check output.num_clusters == nc "Input and output must have the same number of clusters"
  @check nc > 1 "The pushforward term needs at least two clusters"
  one_step_data = (
    input = _merge_data(input.second_stage,output.first_stage),
    output = output.second_stage
  )
  
  in_first_forward = _get_clusters(input.first_stage,2:nc,nc)
  in_backward = _get_clusters(one_step_data.input,1:(nc-1),nc)
  out_first_forward = _get_clusters(output.first_stage,2:nc,nc)
  pushforward_data = (
    input = in_first_forward,
    output = out_first_forward,
    metadata = in_backward
  )

  return (one_step_data,pushforward_data)
end

function train_model!(
  train_state,
  (one_step,pushforward)::NamedTuple,
  stats,
  lr_scheduler,
  loss,
  args...;
  logger,λ=TData(1),warmup_epochs=0
  )

  # one-step term + pushforward term; pred is passed as data, so it is constant
  # for Enzyme (stop-gradient)
  function rollout_loss(model,ps,st,(one_step_b,pushforward_b,pred))
    l_one_step,st,_ = loss(model,ps,st,(one_step_b.input,one_step_b.output))
    ŷ,st = model(_merge_data(pushforward_b.input,pred),ps,st)
    l_pushforward = loss(ŷ,pushforward_b.output)
    return l_one_step + TData(λ)*l_pushforward,st,(;)
  end

  init!(logger)

  predict = nothing

  Reactant.with_config(;dot_general_precision=Reactant.PrecisionConfig.HIGH) do
    for epoch in 1:logger.max_epochs
      local current_loss = zero(TData)

      for (raw_one_step,raw_pushforward) in zip(one_step,pushforward)
        one_step_batch = raw_one_step |> XDEV

        if epoch ≤ warmup_epochs
          _,loss_val,_,train_state = Lux.Training.single_train_step!(
            Lux.AutoEnzyme(),
            loss,
            (one_step_batch.input,one_step_batch.output),
            train_state;
            return_gradients=Val(false)
          )
        else
          pushforward_batch = raw_pushforward |> XDEV
          ps = train_state.parameters
          st = Lux.testmode(train_state.states)
          if isnothing(predict)
            predict = Reactant.@compile train_state.model(pushforward_batch.metadata,ps,st)
          end
          # plain forward pass outside the differentiated call
          ŷ, = predict(pushforward_batch.metadata,ps,st)
          _,loss_val,_,train_state = Lux.Training.single_train_step!(
            Lux.AutoEnzyme(),
            rollout_loss,
            (one_step_batch,pushforward_batch,ŷ),
            train_state;
            return_gradients=Val(false)
          )
        end

        current_loss += TData(loss_val)
      end
      current_loss /= length(one_step)

      step_scheduler!(lr_scheduler,train_state.optimizer_state,epoch,current_loss;verbose=logger.verbose)

      update!(logger,epoch,current_loss)
    end
  end

  finalise!(logger)
  return NeuralOperator(train_state,stats)
end

# utils

_in_dims(inputs,outputs) = dimension(inputs)
# rollout: the previous state is appended to the fixed data
_in_dims(inputs::TwoStageBuckets,outputs::TwoStageBuckets) = dimension(inputs) + dimension(outputs)

_shape_factor(::KernelStyle) = 1
_edge_dims(::KernelStyle) = 0

_shape_factor(s::IntegralStyle) = _shape_factor(get_message_rule(s.measure))
_edge_dims(s::IntegralStyle) = _edge_dims(get_message_rule(s.measure))

_shape_factor(::MPRule) = 1
_shape_factor(::PlainMP) = 2
_shape_factor(::AnchoredMP) = 2

_edge_dims(::MPRule) = 0
_edge_dims(::PlainMP) = 1
_edge_dims(::AnchoredMP) = 1
_edge_dims(::CompositeMP) = 1

function _selected_fixed_dims(::DataFormatter{A,B},fixed_dims::Int,coord_dims::Int) where {A,B}
  if coord_dims > 0 && fixed_dims > coord_dims
    (A ? coord_dims : 0) + (B ? (fixed_dims - coord_dims) : 0)
  else
    (A || B) ? fixed_dims : 0
  end
end

_augment_dims(::DataFormatter{<:Any,<:Any,C}) where C = C

function _get_inner_dims(s,d,fixed_dims,in_dims,coord_dims=0)
  sel_fixed = _selected_fixed_dims(d,fixed_dims,coord_dims)
  _shape_factor(s) * (sel_fixed + _augment_dims(d)*in_dims) + _edge_dims(s)
end