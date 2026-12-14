"""
    module NonlinearROMs

Neural-operator surrogates for parameterised PDEs, built on
[`Gridap.jl`](https://github.com/gridap/Gridap.jl) and
[`GridapROMs.jl`](https://github.com/gridap/GridapROMs.jl).

- **Data** — [`EvaluationPoints`](@ref) (FE nodes, cell points or quadrature
  points) on which [`discretise`](@ref) samples a [`FeatureBundle`](@ref) of
  parameterised coefficients and FE solutions as `(D,N,K)` arrays;
  [`Projection`](@ref)s/[`RieszProjection`](@ref)s map point values to DoFs, and
  [`interpolate`](@ref) maps predictions back to `FEFunction`s.

- **Models** — [`KernelNeuralModel`](@ref): kernel neural operators, with the
  integral kernel discretised by an [`InducedMeasure`](@ref), either on a radius
  graph ([`build_graph`](@ref)) or through an FE space (a [`Projection`](@ref)),
  or spectral ([`FourierStyle`](@ref)).

- **Training** — [`NeuralSolver`](@ref)/[`neural_operator`](@ref) train through
  a Lux/Reactant/Enzyme pipeline, with configurable normalisation and
  [`ProjectionLoss`](@ref)es in the norms of the FE space and, for linear
  problems, a [`PhysicsInformedLoss`](@ref) on the FE residual;
  [`RolloutNeuralSolver`](@ref) trains autoregressive operators for transient
  problems ([`RolloutData`](@ref)).
"""
module NonlinearROMs

using Enzyme
using FFTW
using FillArrays
using ForwardDiff
using LinearAlgebra
using Lux
using MLUtils
using NNlib
using NearestNeighbors
using Optimisers
using Random
using Reactant
using SparseArrays
using Statistics

using Gridap
using Gridap.Algebra
using Gridap.Arrays
using Gridap.CellData
using Gridap.FESpaces
using Gridap.Fields
using Gridap.Geometry
using Gridap.Helpers
using Gridap.MultiField
using Gridap.Polynomials
using Gridap.ReferenceFEs
using Gridap.TensorValues

using GridapROMs
using GridapROMs.DofMaps
using GridapROMs.ParamDataStructures
using GridapROMs.ParamFESpaces
using GridapROMs.ParamODEs
using GridapROMs.ParamSteady
using GridapROMs.RBSteady
using GridapROMs.RBTransient
using GridapROMs.Utils

import Clustering: kmeans
import DataStructures: OrderedDict
import Gridap.Fields: GenericField
import Gridap.Geometry: Grid
import Gridap.FESpaces: interpolate
import Gridap.ReferenceFEs: PointValue
import GridapROMs.ParamODEs: TransientParamFESolution
import GridapROMs.RBSteady: Projection,project
import Lux: AbstractLuxLayer,AbstractLossFunction
import NNlib: gather,scatter
import Random: AbstractRNG
import SparseArrays: AbstractSparseMatrix
import StaticArrays: MVector,SVector
import UnPack: @unpack

export TrainingLog
export ZScore
export MScoreStyle
export RScoreStyle
export ZScoreStyle
export ProjectionLoss
export visualise
export normalise!
export denormalise!
include("Utils.jl")

export IN 
export OUT 
export Circle 
export Flower
export Parallelogram
export Sphere 
export ParamGeo
export ParamCircleGeo
export ParamFlowerGeo
export ParamParallelogramGeo
export ParamSphereGeo 
export Binary
export Fraction
export Standard
export WeightStrategy
export RefWeightStrategy
export ParameterTrajectories
export SBMFESpace
export level_set
export compute_weights
export distance
export shifted_distance
export distance_field
export shifted_distance_field
export shifted_function
export meanᵧ
export move
include("ShiftedBoundary.jl")

export LRScheduler
export CosineAnnealing
export ReduceLROnPlateau
export Optimiser
include("LRSchedulers.jl")

export FeatureBundle
export RolloutData
export DataFormatter
export SpatialKernelFormatter
export FeatureKernelFormatter
export StateKernelFormatter
export FullKernelFormatter
export Sampler
export DataAugmentation
export DataRegularisation
include("DataInterface.jl")

export AbstractGraph
export WeightedGraph
export LandmarkSampling
export RandomSampling
export FarthestPointSampling
export KMeansSampling
export select_landmarks
export build_nystrom_graph
export gather_data
export scatter_data
export attention
export build_graph
include("GraphsInterface.jl")

export EvaluationPoints
export NodalPoints
export CellPoints
export discretise
include("EvaluationPoints.jl")

export IndicatorField
export IndicatorBasis
export NeuralProjection
export Projection
export RieszProjection
export NoProjection
export LinearProjection
export EvaluationPointsIds
export build_projection
include("NeuralProjections.jl")

export ProjectionLoss
export PhysicsInformedLoss
include("Losses.jl")

export InducedMeasure
export GraphMeasure
export NystromMeasure
export MPRule
export PlainMP
export AnchoredMP
export DifferenceMP
export CompositeMP
export combine_message
export integration
include("InducedMeasures.jl")

export AbstractIntegralKernel
export IntegralKernel
export FourierKernel
export AttentionKernel
export MultipleAttentionKernel
export KernelNeuralLayer
export Lift
export Project
include("IntegralKernels.jl")

export RoPELayer
include("NeuralLayers.jl")

export NeuralModel
export KernelStyle
export IntegralStyle
export FourierStyle
export KernelNeuralModel
export NOMAD
export MultiLayerPerceptron
include("NeuralModels.jl")

export NeuralSolver
export RolloutNeuralSolver
export NeuralOperator
export neural_operator
export replace_measure
include("NeuralOperators.jl")

export train
export resolve_batch_size
include("NeuralTraining.jl")

export DiagnosticLayer
export diagnose
export branch_ratio
export effective_rank
export saturation
export probe_r2
include("Diagnostics.jl")

end # module
