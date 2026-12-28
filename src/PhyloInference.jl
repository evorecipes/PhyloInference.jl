"""
    PhyloInference

Modular, high-performance Julia package for Maximum Likelihood (ML), Maximum A Posteriori (MAP),
and full Bayesian (MCMC + HMC/NUTS hybrid) phylogenetic inference from multiple sequence alignments
of nucleotides, codons, amino acids, or partitioned mixtures.

Features a RevBayes-inspired graphical model DSL (`@phylomodel`), BEAGLE-style partial-likelihood
caching, linear-time O(N) analytical pruning gradients, and first-class package extensions for
`Phylodynamics.jl`, `BioSequences.jl`, and `KernelAbstractions.jl`.
"""
module PhyloInference

using AbstractMCMC
using Dates
using Distributions
using ForwardDiff
using Libdl
using LinearAlgebra
using LogDensityProblems
using LogExpFunctions
using MCMCDiagnosticTools
using Optim
using PhyloInterfaces
import PhyloInterfaces: ntips,
                        ninternal,
                        ntotal_nodes,
                        root_node,
                        is_tip,
                        is_root,
                        tip_labels,
                        edge_matrix,
                        branch_lengths,
                        tree_length,
                        tip_dates,
                        tip_states,
                        node_heights,
                        node_times,
                        root_distances,
                        root_height,
                        read_newick,
                        write_newick,
                        trees,
                        demes,
                        ndemes,
                        trajectory_heights,
                        trajectory_times,
                        birth_matrices,
                        migration_matrices,
                        population_vectors,
                        tree_logpdf,
                        tree_logpdf_and_height_gradient!,
                        supports_ad_params
using Printf
using Random
using Serialization
using SpecialFunctions
using Statistics

# Phase 1: Alphabets, Alignments, I/O, Trees
export AbstractAlphabet,
       DNAAlphabet,
       RNAAlphabet,
       AAAlphabet,
       GeneticCode,
       STANDARD_GENETIC_CODE,
       VERTEBRATE_MITOCHONDRIAL_CODE,
       INVERTEBRATE_MITOCHONDRIAL_CODE,
       BACTERIAL_GENETIC_CODE,
       CodonAlphabet,
       DiscreteTraitAlphabet,
       discrete_trait_alignment,
       nstates,
       symbols,
       chars_per_site,
       state_index,
       fill_tip_likelihood!,
       is_transition,

       SitePatterns,
       SiteAlignment,
       PartitionedAlignment,
       ntaxa,
       nsites,
       npatterns,
       npartitions,
       taxa_names,
       empirical_frequencies,
       subset_sites,
       dna_to_codon_alignment,
       reorder_taxa,
       parse_fasta,
       read_fasta,
       write_fasta,
       parse_phylip,
       read_phylip,
       write_phylip,
       parse_nexus_alignment,
       read_nexus_alignment,
       write_nexus_alignment,

       AbstractPhyloTree,
       AbstractUnrootedTree,
       AbstractRootedTree,
       AbstractTimeTree,
       AbstractDemographicTrajectory,
       UnrootedTree,
       TimeTree,
       ntips,
       ninternal,
       ntotal_nodes,
       root_node,
       is_tip,
       is_root,
       tip_labels,
       branch_lengths,
       tree_length,
       edge_matrix,
       tip_dates,
       tip_states,
       node_heights,
       root_distances,
       trees,
       demes,
       trajectory_heights,
       trajectory_times,
       birth_matrices,
       migration_matrices,
       population_vectors,
       postorder_nodes,
       postorder_internal_nodes,
       preorder_nodes,
       node_times,
       root_height,
       sync_branch_lengths!,
       is_valid_timetree,
       mark_dirty_to_root!,
       mark_all_dirty!,
       clear_dirty!,
       copy_into!,
       sibling,
       read_newick,
       write_newick,
       parse_nexus_trees,
       read_nexus_trees,
       write_nexus_trees,
       offset_heights!,
       prune_tree,
       reroot_tree,
       unrooted_topology_logpdf,
       rooted_topology_logpdf,
       map_tree,
       mr_consensus_tree,
       AbstractTreeConstraint,
       CladeConstraint,
       BackboneConstraint,
       SoftBoundUniform,
       MRCAPrior,
       satisfies_constraint,
       satisfies_constraints,
       ConstrainedTreePrior,
       pairwise_distances,
       neighbor_joining,
       upgma,
       parsimony_stepwise_tree,
       DistanceEstimate,
       BitPackedDNA,
       bitpacked_pair_counts,
       bitpacked_distance,
       bitpacked_distance_matrix,
       SparseDistanceOracle,
       patristic_distance_matrix,
       query_distance!,
       adaptive_placement_tree,
       landmark_spectral_tree,
       date_unrooted_tree,
       ClockSignalReport,
       clock_signal_check,
       lorentz_dot,
       lorentz_lift,
       lorentz_lift!,
       lorentz_origin,
       lorentz_project!,
       lorentz_dist,
       lorentz_dist_exact,
       lorentz_exp_map,
       lorentz_log_map,
       lorentz_parallel_transport,
       lorentz_einstein_midpoint!,
       lorentz_wrapped_normal_sample,
       lorentz_wrapped_normal_logpdf,
       hyperbolic_mds,
       embed_tree_lorentz,
       lorentz_distance_matrix,
       decode_lorentz_tree,
       decode_lorentz_timetree,
       LorentzSPROperator,
       HeightStratifiedLorentzSPROperator,
       UnrootedLorentzFitchSPROperator,
       spr_escape_unrooted!,
       recenter_lorentz_spr!,
       bipartitions,
       rf_distance,

# Phase 2: Substitution Models, RHAS, Molecular Clocks, Tree Priors
       AbstractSubstitutionModel,
       ReversibleEigenCache,
       build_reversible_cache,
       eigen_cache,
       accumulate_frechet_adjoint!,
       finalize_frechet_adjoint!,
       alphabet,
       frequencies,
       rate_matrix,
       transition_matrix!,
       transition_matrix,
       transition_derivative!,
       transition_derivative,
       transition_and_derivative!,
       JC69,
       K80,
       F81,
       HKY85,
       TN93,
       GTR,
       MG94,
       GY94,
       EmpiricalCodonModel,
       ECM_default,
       f3x4_codon_frequencies,
       EmpiricalAAModel,
       LG,
       WAG,
       JTT,
       Dayhoff,
       PoissonAA,
       GTR_AA,
       MixtureSubstitutionModel,
       DiscreteTraitModel,
       Mk,
       FreeBinary,
       OrderedRateMatrix,
       FreeK,
       UNREST,
       GLMDiscreteTraitModel,
       glm_design_matrix,
       standardize_glm_predictors,
       BSSVSIndicatorPrior,
       bssvs_prior_inclusion_prob,
       bssvs_bayes_factors,
       ancestral_state_probabilities,
       sample_ancestral_states,
       expected_markov_jumps_and_rewards,
       markov_jump_skyline,
       ncomponents,

       ContinuousTraitData,
       ndims_trait,
       AbstractContinuousTraitModel,
       BrownianTraitModel,
       RRWTraitModel,
       OUTraitModel,
       diffusion_precision_2d,
       trait_dimension,
       continuous_trait_loglikelihood,
       ancestral_continuous_trait_means,
       sample_ancestral_continuous_traits,
       simulate_continuous_traits,
       PhyloContinuousTrait,

       AbstractRateModel,
       UniformRates,
       DiscreteGamma,
       InvariantSites,
       GammaInvariant,
       FreeRate,
       ncategories,
       category_rates,
       category_weights,

       AbstractClockModel,
       NoClock,
       StrictClock,
       UncorrelatedRelaxedClock,
       UCLNClock,
       UCEDClock,
       BranchRatePrior,
       LocalClock,
       AutocorrelatedBMClock,
       AutocorrelatedBMClockPrior,
       branch_rate,
       branch_substitutions!,
       branch_substitutions,
       clock_logprior,
       effective_branch_rates,

       AbstractTreePrior,
       AbstractStructuredCoalescentPrior,
       UniformTreePrior,
       YulePrior,
       BirthDeathPrior,
       RevBirthDeathPrior,
       EpisodicBirthDeathPrior,
       HSMRFPrior,
       GMRFOrder2Prior,
       FossilizedBirthDeathPrior,
       is_sampled_ancestor,
       n_sampled_ancestors,
       BirthDeathSkylinePrior,
       ConstantCoalescentPrior,
       CollapsedConstantCoalescentPrior,
       CollapsedPiecewiseCoalescentPrior,
       coalescent_intensity,
       sample_collapsed_Ne,
       rao_blackwell_Ne_summary,
       SkylineCoalescentPrior,
       SkygridCoalescentPrior,
       DemographicTrajectory,
       constant_trajectory,
       ndemes,
       solve_demographic_ode,
       structured_coalescent_logpdf,
       structured_coalescent_reverse_adjoint!,
       structured_coalescent_ancestral_states,
       demographic_trajectory,
       IslandStructuredCoalescentPrior,
       ODEStructuredCoalescentPrior,
       StructuredCoalescentTrajectoryPrior,
       SIRStructuredCoalescentPrior,
       TwoDemeSIRStructuredCoalescentPrior,
       tree_logpdf,
       tree_logpdf_and_height_gradient!,
       supports_ad_params,

# Phase 3: Pruning Likelihood, BEAGLE Backend, O(N) Analytical Gradients & Simulator
       AbstractLikelihoodCache,
       AbstractLikelihoodBackend,
       NativeBackend,
       Float32Backend,
       Float32TreeLikelihoodCache,
       ExactRepeatBackend,
       AutoBackend,
       SiteRepeatLikelihoodCache,
       repeat_compression_stats,
       BeagleBackend,
       BeagleTreeLikelihoodCache,
       beagle_available,
       beagle_version,
       beagle_resources,
       make_likelihood_cache,
       TreeLikelihoodCache,
       effective_ncategories,
       checkpoint_cache!,
       rollback_cache!,
       tree_loglikelihood!,
       tree_loglikelihood,
       partitioned_loglikelihood,
       parse_coding,
       ascertainment_loglikelihood,
       site_loglikelihoods!,
       site_loglikelihoods,
       loglikelihood_and_branch_gradient!,
       loglikelihood_and_height_gradient!,
       loglikelihood_and_full_adjoint,
       FullLikelihoodAdjoint,
       clock_rate_gradient,
       transition_012!,
       edge_loglik_and_derivs,
       optimize_edge_newton,
       populate_all_up_messages!,
       compute_path_up_message!,
       directional_branch_and_nni_sweep!,
       resolve_polytomies_ml!,
       DirectionalScratch,
       score_narrow_exchange_directional!,
       simulate_alignment,

# Phase 4: RevBayes-Style Graphical Model DSL, Bijectors & Compiler
       AbstractBijector,
       IdentityBijector,
       LogBijector,
       LogitBijector,
       PositiveVectorBijector,
       SimplexBijector,
       TimeTreeHeightBijector,
       unconstrained_dim,
       to_constrained,
       to_unconstrained!,
       logabsdetjac,
       decode_heights!,
       encode_heights!,
       pullback_heights!,
       default_bijector,
       PhyloCTMC,
       AbstractDAGNode,
       ConstantNode,
       DeterministicNode,
       StochasticNode,
       ModelDAG,
       add_constant!,
       add_deterministic!,
       add_stochastic!,
       mark_node_dirty!,
       set_value!,
       evaluate!,
       evaluate_tree_move!,
       logprior,
       loglikelihood,
       logjoint,
       checkpoint!,
       rollback!,
       tree_nodes,
       continuous_nodes,
       observed_nodes,
       ContinuousBlockLogDensity,
       BranchRateBijector,
       IdentityVectorBijector,
       compile_continuous_block,
       pack_unconstrained,
       unpack_unconstrained!,
       @phylomodel,

# Phase 5: ML, MAP, Phylogenetic MCMC Operators, HMC/NUTS Hybrid & Diagnostics
       AbstractPhyloOperator,
       OperatorStats,
       acceptance_rate,
       operator_weight,
       operator_name,
       step_operator!,
       NodeHeightOperator,
       RootHeightScaleOperator,
       TreeScaleOperator,
       UpDownOperator,
       NarrowExchangeOperator,
       InformedNarrowExchangeOperator,
       WideExchangeOperator,
       SubtreeSlideOperator,
       UnrootedNNIOperator,
       InformedUnrootedNNIOperator,
       FitchParsimonyCache,
       build_fitch_cache,
       fitch_parsimony_score!,
       BranchLengthScaleOperator,
       UnrootedTreeScaleOperator,
       ScaleOperator,
       SlideOperator,
       SimplexDirichletOperator,
       bactrian_draw,
       BactrianScaleOperator,
       BactrianSlideOperator,
       BactrianVectorScaleOperator,
       BactrianVectorSlideOperator,
       BitFlipOperator,
       BactrianNodeHeightOperator,
       BactrianRootHeightScaleOperator,
       BactrianTreeScaleOperator,
       BactrianUpDownOperator,
       HeightCutoffUpDownOperator,
       HeteroCoordinatedCrownRateOperator,
       BactrianSubtreeSlideOperator,
       CoordinatedHeightRateOperator,
       CoordinatedSubtreeRateOperator,
       UCLNStdevRescaleOperator,
       UCLNHyperparameterBlockOperator,
       UCLNRateSwapOperator,
       UCLNNonCenteredHMCOperator,
       UCLNJointHeightRateHMCOperator,
       SkygridBlockOperator,
       AVMVNOperator,
       StructuredCoalescentBlockOperator,
       ConditionalCladeDistribution,
       fit_ccd,
       ccd_topology_logpdf,
       ccd_logpdf,
       sample_ccd_tree,
       CCDTopologyOperator,
       NUTSOperator,
       SliceOperator,
       EllipticalSliceOperator,
       SubtreeScaleOperator,
       FixedNodeHeightSPROperator,
       RateAgeBetaShiftOperator,
       CollapseExpandFossilBranchOperator,
       FossilTipTimeSlideOperator,
       HSMRFHyperpriorGibbsOperator,
       ConjugateInverseWishartOperator,
       PowerPosteriorResult,
       beta_power_schedule,
       read_power_posterior_file,
       stepping_stone_marginal_likelihood,
       path_sampling_marginal_likelihood,
       power_posterior,
       nrpt_marginal_likelihood,
       MultiFidelityMarginalLikelihoodResult,
       multifidelity_marginal_likelihood,
       log_bayes_factor,
       site_loglikelihood_matrix,
       waic,
       cpo,
       psis_loo,
       alignment_pps_statistics,
       continuous_trait_pps_statistics,
       posterior_predictive_simulation,
       MCMCCheckpoint,
       save_checkpoint,
       load_checkpoint,
       AbstractStoppingRule,
       MinESSRule,
       MaxTimeRule,
       RhatRule,
       SBCResult,
       run_sbc,
       PhyloFitResult,
       fit_ml,
       fit_map,
       WarmStartResult,
       warmstart_timetree,
       PhyloPosterior,
       nsamples,
       PhyloMCMCSampler,
       default_operators,
       sample_mcmc,
       multi_chain_summary,
       NRPTResult,
       default_temperature_ladder,
       sample_nrpt,
       hpd_interval,
       summarize_posterior,
       clade_credibilities,
       mcc_tree,
       write_beast_log,
       write_beast_trees,

# Phase 6: Weakdep Package Extension Hooks (Phylodynamics.jl, BioSequences.jl, KernelAbstractions.jl)
       to_phylodynamics_tree,
       to_dated_tree,
       from_phylodynamics_tree,
       to_demographic_trajectory,
       StructuredCoalescentPrior,
       GLCTCoalescentPrior,
       SAASIPrior,
       MTBDPrior,
       MomentCoalescentPrior,
       InfectionAgeCoalescentPrior,
       ReactionNetworkCoalescentPrior,
       ReactionNetworkMTBDPrior,
       warmstart_phylodynamics,
       posterior_branch_jumps,
       structural_tree_ppc,
       AbstractDualFidelityTreePrior,
       is_pseudo_marginal,
       supports_tree_hmc,
       supports_free_fixed_height_topology,
       is_reversible,
       LBDPExactPrior,
       SCMGPSurrogatePrior,
       MGPPrior,
       MGPDADiagnostics,
       MGPResult,
       sample_mgp_mcmc,
       mgp_importance_diagnostics,
       gpu_contract_child!

"""Convert a `TimeTree` to `Phylodynamics.PhyloTree` (requires `using Phylodynamics`)."""
function to_phylodynamics_tree end

"""Convert a `TimeTree` to `Phylodynamics.DatedTree` (requires `using Phylodynamics`)."""
function to_dated_tree end

"""Convert a `Phylodynamics.PhyloTree` to `PhyloInference.TimeTree` (requires `using Phylodynamics`)."""
function from_phylodynamics_tree end

"""Convert a `Phylodynamics.TFGY` to a smooth `PhyloInference.DemographicTrajectory` (requires `using Phylodynamics`)."""
function to_demographic_trajectory end

"""Structured coalescent tree prior wrapping `Phylodynamics.colik` (requires `using Phylodynamics`)."""
function StructuredCoalescentPrior end

"""GLCT phase-type structured coalescent tree prior wrapping `Phylodynamics.solve_glct_tfgy` (requires `using Phylodynamics`)."""
function GLCTCoalescentPrior end

"""Sampling-aware MTBD tree prior wrapping `Phylodynamics.saasi_loglik` (requires `using Phylodynamics`)."""
function SAASIPrior end

"""General cross-deme Multi-Type Birth-Death-Migration-Sampling tree prior with exact O(N) adjoint height gradients (requires `using Phylodynamics`)."""
function MTBDPrior end

"""O(1)-in-N differentiable moment-closure synthetic-likelihood structured coalescent prior (requires `using Phylodynamics`)."""
function MomentCoalescentPrior end

"""Differentiable continuum infection-age PDE structured coalescent tree prior (requires `using Phylodynamics`)."""
function InfectionAgeCoalescentPrior end

"""Single-pass reverse-mode full-adjoint structured coalescent prior compiled from any `Catalyst.ReactionSystem` or `CompiledReactionNetworkODE` (requires `using Phylodynamics`)."""
function ReactionNetworkCoalescentPrior end

"""Single-pass reverse-mode full-adjoint nonlinear compartmental MTBD tree prior compiled from any `Catalyst.ReactionSystem` or `CompiledReactionNetworkODE` (requires `using Phylodynamics`)."""
function ReactionNetworkMTBDPrior end

"""Unified phylodynamic warm-start pipeline wrapping `treedater_date` / `lsd_date` / `sc_laplace_warmstart` / `run_mif2` / `phylandml` (requires `using Phylodynamics`)."""
function warmstart_phylodynamics end

"""Map posterior Van Loan expected jumps and Hobolth–Stone stochastic-map jumps onto posterior trees / MCC tree (requires `using Phylodynamics`)."""
function posterior_branch_jumps end

"""Mechanistic structural tree-shape posterior predictive check using `multi_time_mahalanobis` and `newman_assortativity_moments` (requires `using Phylodynamics`)."""
function structural_tree_ppc end

"""Exact analytical linear birth-death-sampling MGP tree prior wrapping `Phylodynamics.lbdp_exact_loglik` (requires `using Phylodynamics`)."""
function LBDPExactPrior end

"""Deterministic structured-coalescent MGP surrogate tree prior wrapping `Phylodynamics.sc_mgp_surrogate_loglik` (requires `using Phylodynamics`)."""
function SCMGPSurrogatePrior end

"""Dual-fidelity stochastic Marginal Genealogy Process (MGP) tree prior combining SC surrogate + seeded particle filter (requires `using Phylodynamics`)."""
function MGPPrior end

"""GPU/accelerator pruning contraction kernel (requires `using KernelAbstractions`)."""
function gpu_contract_child! end

include("alphabets/alphabets.jl")
include("alignments/alignments.jl")
include("alignments/io.jl")
include("trees/trees.jl")
include("trees/newick.jl")
include("trees/tree_utils.jl")
include("trees/constraints.jl")
include("trees/builders.jl")
include("trees/sparse_init.jl")
include("trees/hyperbolic.jl")

include("models/substitution/reversible.jl")
include("models/substitution/nucleotide.jl")
include("models/substitution/codon.jl")
include("models/substitution/aminoacid.jl")
include("models/substitution/mixture.jl")
include("models/rhas/rhas.jl")
include("models/clocks/clocks.jl")
include("models/substitution/discrete_trait.jl")
include("models/substitution/revbayes_models.jl")
include("models/treepriors/treepriors.jl")
include("models/treepriors/revbayes_priors.jl")
include("models/treepriors/collapsed_coalescent.jl")
include("models/treepriors/structured_coalescent.jl")
include("models/treepriors/structured_coalescent_adjoint.jl")
include("models/continuous_traits.jl")

include("likelihood/pruning.jl")
include("likelihood/pruning_fp32.jl")
include("likelihood/site_repeats.jl")
include("likelihood/beagle.jl")
include("likelihood/ascertainment.jl")
include("likelihood/gradients.jl")
include("likelihood/simulator.jl")

include("dag/bijectors.jl")
include("dag/dag.jl")
include("dag/dsl.jl")
include("likelihood/directional_local.jl")

include("inference/operators.jl")
include("inference/bactrian_operators.jl")
include("inference/avmvn_operator.jl")
include("inference/locally_balanced.jl")
include("inference/lorentz_spr.jl")
include("inference/unrooted_lorentz_spr.jl")
include("inference/revbayes_operators.jl")
include("inference/hmc.jl")
include("inference/ml_map.jl")
include("inference/checkpoint_and_sbc.jl")
include("inference/mcmc.jl")
include("inference/nrpt.jl")
include("inference/marginal_likelihood.jl")
include("inference/model_selection.jl")
include("inference/delayed_acceptance.jl")
include("inference/pps.jl")
include("inference/diagnostics.jl")
include("inference/ccd_sbn.jl")

function __init__()
    PhyloInterfaces.register_newick_reader!(_AutoPhyloInferenceTree; priority = 10, kwarg_hint = :rooted)
end

end # module PhyloInference
