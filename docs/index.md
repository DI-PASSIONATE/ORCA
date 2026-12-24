---
description: >-
  ORCA (Open RF Integrated Circuit Automation) is an open-source EDA tool for  
  AI-assisted RFIC design: a pipeline that turns any parametric GDS geometry
  into a trained neural network surrogate model of an RFIC component, with gdsfactory
  layout generation, Palace full-wave EM simulation, PyTorch training and ONNX
  export for fast RFIC optimization with COBRA.
---

# ORCA: Open RF Integrated Circuit Automation

<div style="display:flex; align-items:center; gap:1.5rem; flex-wrap:wrap;">
	<img src="logo.png" alt="ORCA logo" width="300"/>
	<p style="margin:0; flex:1; min-width:240px;">
		ORCA (Open RF Integrated Circuit Automation) builds surrogate models of RF integrated circuit components by combining parametric GDS layout generation, full-wave electromagnetic simulation, and neural network training and export in one automated pipeline.
	</p>
</div>


<div style="display:grid; grid-template-columns: minmax(260px, 1.2fr) minmax(180px, 0.8fr); gap:1.2rem; align-items:start;">
	<div>
		<p style="margin:0 0 .35rem 0; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; opacity:.8;">Authors</p>
		<p style="margin:0; line-height:1.55;">
			<a href="https://orcid.org/0009-0002-6315-1538">Gianluca Simone</a>,
			<a href="https://orcid.org/0009-0003-6526-5464">David Lurz</a>,
			<a>Martin Grund</a>,
			<a href="https://orcid.org/0009-0007-5891-7582">Fabian Schneider</a>,
			<a href="https://orcid.org/0000-0002-8422-5391">Michael Loose</a>,
			<a href="https://orcid.org/0000-0002-9600-2988">Sascha Breun</a>,
			<a href="https://orcid.org/0009-0002-7827-7205">Manuel Koch</a>,
			<a href="https://scholar.google.com/citations?user=74ugHPcAAAAJ&hl=de">Robert Weigel</a>,
			<a href="https://orcid.org/0000-0002-2777-4722">Norman Franchi</a>
		</p>
	</div>
	<div>
		<p style="margin:0 0 .35rem 0; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; opacity:.8;">Published</p>
		<p style="margin:0;"><a href="https://doi.org/10.1109/SBCCI69725.2026.11706804">SBCCI 2026</a> (conference contribution)</p>
	</div>
</div>


## Main Capabilities

- Parametric GDS layout generation via [gdsfactory](https://github.com/gdsfactory/gdsfactory).
- Full-wave electromagnetic simulation via [Palace](https://github.com/awslabs/palace).
- Automatic dataset construction from simulation results.
- Neural network training (PyTorch) with feature engineering pipelines.
- ONNX export for portable, simulator-ready surrogate models.
- GUI workflow and script-first workflow.
- Pre-trained models and geometry examples included.

## Start Here

- New users: go to [Installation](setup.md).
- First successful run: [Quickstart](running_orca.md).
- Understand the stages: [Pipeline Stages](pipeline.md).
- Bring your own geometry: [Custom Classes](custom_class.md).
- Publish a trained model: [Sharing Models on Hugging Face](sharing_models.md).
- Need a transmission line in SG13G2: [Transmission Lines](transmission_lines.md), ready to use without any simulation.
- API details: see the source and docstrings in [`src/orca/`](https://github.com/DI-PASSIONATE/ORCA/tree/main/src/orca).

## Core Concepts

ORCA automates the full loop from geometry to a trained, exported surrogate model.

### Pipeline Workflow

```mermaid
flowchart LR
		A[Geometry Class] --> B[GDSGenerator]
		B --> X[DRCChecker]
		X --> C[GDSConverter]
		C --> D[PalaceSimulator]
		D --> E[S-Parameter Dataset]
		E --> F[ModelTrainer]
		F --> G[OnnxExporter]
		G --> H[ModelTester]
		H --> I[.onnx Surrogate]
```

### Pipeline Stages

| Stage | Purpose |
|---|---|
| `GDSGenerator` | Samples geometry parameters and writes GDS layout files |
| `DRCChecker` | Snaps layouts to the manufacturing grid and drops those violating the SG13G2 design rules or with port markers off their metal |
| `GDSConverter` | Converts GDS files to Palace-compatible mesh inputs |
| `PalaceSimulator` | Runs full-wave EM simulations and stores Touchstone results |
| `ModelTrainer` | Trains a PyTorch neural network on the simulation dataset |
| `OnnxExporter` | Exports the trained model to portable ONNX format |
| `ModelTester` | Evaluates prediction accuracy against held-out simulation data |

### Geometry Class

A geometry class defines everything ORCA needs to sample and simulate a component:

- **Parameter ranges** via `InputParameterIterator` of `RangeParameter` / `ChoiceParameter` objects (min/max, step, data type and uniform or log sampling per parameter; space-filling Sobol' (default), Latin hypercube, random or grid picking, with samples on the boundary of the box).
- **GDS generation** via `create_gds_file(name, output_path, params)`.
- **Basis expansions** of the model inputs via `BasisExpansion` (e.g. a Chebyshev expansion of frequency), chosen on `ModelTrainer` and shared by every architecture.
- **Dataset type** (e.g. `GeoToSParamDatasetSingleFrequency`).
- **Model architecture** via `OrcaModel` subclasses registered with `register_model`, chosen on `ModelTrainer(model=...)`.
- **Hyperparameter search space** via the model's `hyperparameter_search_space()` — Optuna distributions per tunable parameter, merged with the trainer's and the basis expansion's.

## Inputs and Outputs

=== "Inputs"

		- A geometry class (`BaseGeometry` subclass) with parameter definitions.
		- A stackup XML file describing the physical layer stack.
		- A Palace simulation configuration file (`.simcfg`).
		- A Palace executable (local or containerised via Apptainer).

=== "Outputs"

		- Touchstone (`.sNp`) S-parameter files per simulated geometry variant.
		- Trained PyTorch model checkpoint.
		- Exported ONNX surrogate model (`.onnx`).
		- Full run context stored under `output/<geometry_name>/`.

## Related Projects

- [COBRA](https://github.com/DI-PASSIONATE/COBRA) consumes ORCA surrogate models for circuit-level RFIC optimization.
- [Palace](https://github.com/awslabs/palace) is used as the full-wave EM solver backend.
- [gdsfactory](https://github.com/gdsfactory/gdsfactory) generates the parametric GDS layouts.
- [gds2palace](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) converts GDS layouts into Palace simulation setups.

---

If you use ORCA in research, see citation information in the repository README.
