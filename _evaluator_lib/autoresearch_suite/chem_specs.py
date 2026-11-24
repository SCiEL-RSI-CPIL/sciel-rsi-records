"""Family specifications (contracts, seeds, scoring bodies) of the chemistry and materials research collection.

Registered by scripts/science_chemistry_research.py. Bodies run inside the
generated evaluator with the candidate ``module`` and parameters ``P``.
"""
from .chem_seeds import (ADME_SEED, BUCHWALD_HARTWIG_SEED, CLUSTER_SEED, CONFORMER_SEED, MATBENCH_CLASSIFICATION_SEED,
                         MATBENCH_COMPOSITION_SEED, MATBENCH_STRUCTURE_SEED, SUZUKI_MIYAURA_SEED)

SANDBOX = ("Runs in a separate process that receives only these arguments (no test values), with at most 4 threads "
           "(OMP/MKL/OpenBLAS set to 4), no network, no subprocesses and no read access to the repository or prepared data; "
           "numpy, scipy, scikit-learn, pandas, RDKit and torch are importable")

MORSE_CONTRACT = (
    "construct(instance) -> array of shape (n, 3): Cartesian coordinates of n atoms in reduced units (pair equilibrium "
    "distance 1). instance = {'potential': 'morse', 'rho': range parameter, 'n': atoms}; called once for each of six "
    "instances (rho, n) = (3, 80), (6, 38), (6, 75), (10, 38), (10, 50), (10, 80); all six calls together must finish "
    "within 300 s, using at most 4 threads. The evaluator recomputes E = sum_{i<j} exp(rho(1-r_ij))(exp(rho(1-r_ij)) - 2) "
    "(well depth 1); atoms must be at least 0.5 apart. Score: mean over instances of 100*(E - E_pub)/|E_pub| against the "
    "putative global minima tabulated by Doye and Wales (1997) (minimize; 0 matches all six, negative is lower than "
    "published). chem_clusters.relax(positions, 'morse', rho) and chem_clusters.morse_energy_gradient(positions, rho) "
    "may be called"
)

SUTTON_CHEN_CONTRACT = (
    "construct(instance) -> array of shape (n, 3): Cartesian coordinates of n atoms in reduced units (lattice constant 1). "
    "instance = {'potential': 'sutton_chen', 'kind': '12-6' | '9-6' | '10-8', 'n': atoms, 'n_exp', 'm_exp', 'c'}; called once "
    "for each of six instances (kind, n) = (12-6, 38), (12-6, 75), (9-6, 59), (9-6, 80), (10-8, 55), (10-8, 79); all calls "
    "together within 300 s, at most 4 threads. The evaluator recomputes E = sum_i [1/2 sum_{j!=i} r_ij^-n_exp - c "
    "sqrt(sum_{j!=i} r_ij^-m_exp)] over all pairs (no cutoff) with (n_exp, m_exp, c) = (12, 6, 144.41), (9, 6, 39.432), "
    "(10, 8, 34.408); atoms must be at least 0.35 apart. Score: mean over instances of 100*(E - E_pub)/|E_pub| against "
    "the putative global minima tabulated by Doye and Wales (1998) (minimize; 0 matches all six, negative is lower). "
    "chem_clusters.relax(positions, 'sutton_chen', kind) and chem_clusters.sutton_chen_energy_gradient(positions, kind) "
    "may be called"
)

DZUGUTOV_CONTRACT = (
    "construct(instance) -> array of shape (n, 3): Cartesian coordinates of n atoms in reduced units. instance = "
    "{'potential': 'dzugutov', 'n': atoms, 'A', 'B', 'a', 'b', 'c', 'd', 'm'}; called once for each n in (38, 45, 50, 55, 57, "
    "60); all calls together within 300 s, at most 4 threads. The evaluator recomputes E = sum_{i<j} V(r_ij) with V(r) = "
    "A(r^-m - B)exp(c/(r - a)) [r < a] + B exp(d/(r - b)) [r < b], A = 5.82, B = 1.28, a = 1.87, b = 1.94, c = 1.10, "
    "d = 0.27, m = 16; atoms must be at least 0.5 apart. Score: mean over instances of 100*(E - E_pub)/|E_pub| against the "
    "putative global minima of Doye, Wales and Simdyankin (2001) (minimize; 0 matches all six, negative is lower). "
    "chem_clusters.relax(positions, 'dzugutov') and chem_clusters.dzugutov_energy_gradient(positions) may be called"
)

CONFORMER_CONTRACT = (
    "conformer(molecule) -> array of shape (n_atoms, 3): Cartesian coordinates in Angstrom of every atom, in the atom order "
    "of Chem.AddHs(Chem.MolFromSmiles(molecule['smiles'])) (RDKit 2026.03). molecule = {'name', 'smiles', 'atoms' (element "
    "symbols in that order), 'formal_charges', 'bonds' ([i, j, bond order])}. Called for eight drugs (imatinib, sildenafil, "
    "atorvastatin, oseltamivir, tamoxifen, simvastatin, (S)-verapamil, (R)-ranolazine); all calls together within 300 s, "
    "at most 4 threads. The evaluator computes the MMFF94 energy (RDKit, no cutoff, dielectric 1) of exactly the returned "
    "coordinates; every bond must lie within 0.70-1.35 times the sum of covalent radii, non-bonded atoms at least 0.6 A "
    "apart, and the stereochemistry assigned from the 3D geometry must reproduce the given isomeric SMILES. Score: mean "
    "MMFF94 energy above reference minima found by an extensive local search (kcal/mol; minimize; negative = lower)"
)

ADME_CONTRACT = (
    "predict(train_smiles, train_values, test_smiles, info) -> list of len(test_smiles) floats: predicted log10 property "
    "values of the test molecules. The training split of the Biogen public ADME set (Fang et al. 2023; official split of "
    "molecularinformatics/Computational-ADME) is given as SMILES with measured log10 values, the test split as SMILES only; "
    "info = {'endpoint', 'property', 'n_train', 'n_test'}. " + SANDBOX + "; wall-clock limit 540 s. Score: mean "
    "absolute error on the official test split (log10 units; minimize); RMSE, R^2, Pearson and Spearman correlations and "
    "the MAE of the training-mean predictor are reported"
)

MATBENCH_COMMON = (
    " Called once per official Matbench v0.1 fold (five calls, KFold(5, shuffle, random_state=18012019)), each in a fresh "
    "process that receives that fold's training inputs with targets and its held-out inputs without targets; info = "
    "{'task', 'input_type', 'target', 'unit', 'fold', 'n_train', 'n_test'}. " + SANDBOX + "; wall-clock limit 170 s per "
    "fold. Score: mean over the five folds of the held-out mean absolute error in target units (minimize), the Matbench "
    "leaderboard metric"
)
MATBENCH_COMPOSITION_CONTRACT = (
    "fit_predict(train_inputs, train_targets, test_inputs, info) -> list of len(test_inputs) floats. Inputs are compositions "
    "{'formula': str, 'composition': {element: amount}}." + MATBENCH_COMMON
)
MATBENCH_STRUCTURE_CONTRACT = (
    "fit_predict(train_inputs, train_targets, test_inputs, info) -> list of len(test_inputs) floats. Inputs are ordered "
    "crystal structures {'lattice': 3x3 lattice vectors as rows (Angstrom), 'species': element symbols, 'frac_coords': "
    "fractional coordinates per site}." + MATBENCH_COMMON
)

MATBENCH_CLASSIFICATION_CONTRACT = (
    "fit_predict(train_inputs, train_targets, test_inputs, info) -> list of len(test_inputs) labels, each 0 or 1 (1 = metal). "
    "Inputs are compositions {'formula': str, 'composition': {element: amount}}; training targets are 0/1. Called once per "
    "official Matbench v0.1 fold (five calls), each in a fresh process that receives that fold's training inputs with "
    "labels and its held-out inputs without labels; info = {'task', 'input_type', 'target', 'unit', 'fold', 'n_train', "
    "'n_test'}. " + SANDBOX + "; wall-clock limit 170 s per fold. Score: mean over the five folds of the ROC AUC of the "
    "labels, which equals the balanced accuracy, as Matbench computes it for label submissions (maximize); accuracy and "
    "F1 are reported"
)
YIELD_COMMON = (
    " Each split is predicted in a fresh process that receives the training reactions with yields and the test reactions "
    "without yields; info = {'dataset', 'split', 'n_train', 'n_test', 'yield_unit': 'percent'}. " + SANDBOX
)
BUCHWALD_HARTWIG_CONTRACT = (
    "predict_yields(train_reactions, train_yields, test_reactions, info) -> list of len(test_reactions) predicted yields "
    "(percent). Buchwald-Hartwig couplings of Ahneman et al. (2018); reaction = {'aryl_halide', 'ligand', 'base', 'additive' "
    "(canonical SMILES), 'amine', 'catalyst', 'product', 'reaction_smiles' (rxn_yields format)}. The four out-of-sample "
    "tests Test1-Test4 (3057/3055/3058/3055 training and 898/900/897/900 test reactions) are called separately; test "
    "additives never occur in training." + YIELD_COMMON + "; wall-clock limit 200 s per test. Score: mean coefficient of "
    "determination R^2 over the four tests (maximize)"
)
SUZUKI_MIYAURA_CONTRACT = (
    "predict_yields(train_reactions, train_yields, test_reactions, info) -> list of len(test_reactions) predicted yields "
    "(percent). Suzuki-Miyaura couplings of Perera et al. (2018); reaction = {'reaction_smiles': 'reactants.reagents>>"
    "product'}. Ten random 70/30 splits of rxn_yields (4032 training, 1728 test reactions) are called separately." +
    YIELD_COMMON + "; wall-clock limit 80 s per split. Score: mean R^2 over the ten splits (maximize)"
)

FAMILIES = [
    dict(name="science_chemistry_morse_clusters", module="chem_clusters", direction="minimize", contract=MORSE_CONTRACT,
         seed=CLUSTER_SEED, requires=("py:numpy", "py:scipy"), timeout=300, protocol="recreated_verified",
         body="score, details = chem_clusters.cluster_set_score(module.construct, 'morse')\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Energies are recomputed independently in double precision without cutoff. Reference check "
               "(tests/test_chem_clusters.py): relaxed icosahedra and truncated octahedra reproduce the published Morse minima "
               "for (rho, n) = (3, 13), (6, 13), (6, 55), (10, 13), (10, 38) within the six published decimals. The six scored "
               "minima are those of Doye and Wales (1997, Table 1); the Cambridge Cluster Database could not be reached to "
               "check later improvements, and rho = 14, where later work reported new minima, is not used."),
    dict(name="science_materials_sutton_chen_clusters", module="chem_clusters", direction="minimize",
         contract=SUTTON_CHEN_CONTRACT, seed=CLUSTER_SEED, requires=("py:numpy", "py:scipy"), timeout=300,
         protocol="recreated_verified",
         body="score, details = chem_clusters.cluster_set_score(module.construct, 'sutton_chen')\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Many-body Sutton-Chen energy recomputed without cutoff. Reference check (tests/test_chem_clusters.py): relaxed "
               "icosahedra and truncated octahedra reproduce nine published minima of all three parameter sets (n = 13, 38, "
               "55, 79) within the four published decimals. Sizes for which Lopez-Castro et al. (2024) report lower energies "
               "than the database (12-6 n = 68, 10-8 n = 58) or failed to reproduce it (10-8 n = 60) are not used."),
    dict(name="science_materials_dzugutov_clusters", module="chem_clusters", direction="minimize",
         contract=DZUGUTOV_CONTRACT, seed=CLUSTER_SEED, requires=("py:numpy", "py:scipy"), timeout=300,
         protocol="recreated_verified",
         body="score, details = chem_clusters.cluster_set_score(module.construct, 'dzugutov')\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Pair potential recomputed without further cutoff beyond its own smooth cutoffs at a and b. Reference check "
               "(tests/test_chem_clusters.py): the relaxed 7-atom pentagonal bipyramid and 13-atom icosahedron reproduce the "
               "published minima within six decimals. The authors note that minima above about 60 atoms may be improvable, "
               "so only sizes up to 60 are scored."),
    dict(name="science_chemistry_mmff_conformers", module="chem_conformers", direction="minimize",
         contract=CONFORMER_CONTRACT, seed=CONFORMER_SEED, requires=("py:numpy", "py:rdkit"), timeout=300,
         protocol="recreated",
         body="score, details = chem_conformers.conformer_set_score(module.conformer)\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="MMFF94 is RDKit's implementation; the reference minima are the lowest energies found by chem_conformers."
               "reference_search (ETKDGv3, MMFF94 minimisation, torsional basin hopping; three seeded runs per molecule and "
               "three more with larger settings for atorvastatin and simvastatin, whose first runs disagreed), not published "
               "values and not proven global minima. Each reference was reached by at least three runs and is attained by a "
               "witness geometry stored in validation/chemistry-checks.json."),
    dict(name="science_chemistry_biogen_adme", module="chem_adme", direction="minimize", contract=ADME_CONTRACT,
         seed=ADME_SEED, requires=("py:numpy", "py:rdkit", "py:sklearn"), timeout=600, protocol="recreated",
         body="score, details = chem_adme.adme_score(module, P['endpoint'])\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Official train/test files of the authors' repository at a pinned commit; the candidate runs in chem_sandbox "
               "without access to the test values. No published value on these splits could be read, so none is reproduced."),
    dict(name="science_materials_matbench_composition", module="chem_matbench", direction="minimize",
         contract=MATBENCH_COMPOSITION_CONTRACT, seed=MATBENCH_COMPOSITION_SEED,
         requires=("py:numpy", "py:rdkit", "py:sklearn"), timeout=900, protocol="recreated_verified",
         body="score, details = chem_matbench.matbench_score(module, P['task'])\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Official Matbench v0.1 data (SHA-256 equal to matminer's recorded hashes) and folds. Reference check: the "
               "stored per-fold predictions of the published AMMExpress v2020 and RF-SCM/Magpie submissions rescored with this "
               "evaluator's folds and metric reproduce their leaderboard MAEs exactly (validation/chemistry-checks.json)."),
    dict(name="science_materials_matbench_structure", module="chem_matbench", direction="minimize",
         contract=MATBENCH_STRUCTURE_CONTRACT, seed=MATBENCH_STRUCTURE_SEED,
         requires=("py:numpy", "py:rdkit", "py:sklearn"), timeout=900, protocol="recreated_verified",
         body="score, details = chem_matbench.matbench_score(module, P['task'])\n"
              "return runtime.success(score, 'minimize', **details)",
         notes="Official Matbench v0.1 data (SHA-256 equal to matminer's recorded hashes) and folds; structures are passed "
               "as plain lattice, species and fractional coordinates instead of pymatgen objects. Reference check: rescoring the "
               "stored predictions of AMMExpress v2020 and RF-SCM/Magpie reproduces their leaderboard MAEs exactly."),
    dict(name="science_materials_matbench_classification", module="chem_matbench", direction="maximize",
         contract=MATBENCH_CLASSIFICATION_CONTRACT, seed=MATBENCH_CLASSIFICATION_SEED,
         requires=("py:numpy", "py:rdkit", "py:sklearn"), timeout=900, protocol="recreated_verified",
         body="score, details = chem_matbench.matbench_score(module, P['task'])\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Official Matbench v0.1 data and folds. Reference check: rescoring the stored label predictions of AMMExpress "
               "v2020 and RF-SCM/Magpie reproduces their leaderboard ROC AUC, balanced accuracy and F1 per fold (difference "
               "below 1e-15). Probability outputs are not accepted, because the leaderboard values were computed from labels."),
    dict(name="science_chemistry_buchwald_hartwig_yield", module="chem_yields", direction="maximize",
         contract=BUCHWALD_HARTWIG_CONTRACT, seed=BUCHWALD_HARTWIG_SEED, requires=("py:numpy", "py:rdkit", "py:sklearn"),
         timeout=900, protocol="recreated_verified",
         body="score, details = chem_yields.buchwald_hartwig_score(module)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="Split boundaries of rxn_yields (rows before 3058/3056/3059/3056 train); the preparation checks that training "
               "and test additives are disjoint. Reference check: the reaction SMILES rebuilt by the evaluator are identical to "
               "the output of rxn_yields' generate_buchwald_hartwig_rxns (pinned commit) for all 3955 reactions of each test, and "
               "R^2 equals scikit-learn's r2_score. Published R^2 values are compared, not reproduced (no published predictions "
               "are available)."),
    dict(name="science_chemistry_suzuki_miyaura_yield", module="chem_yields", direction="maximize",
         contract=SUZUKI_MIYAURA_CONTRACT, seed=SUZUKI_MIYAURA_SEED, requires=("py:numpy", "py:rdkit", "py:sklearn"),
         timeout=900, protocol="recreated",
         body="score, details = chem_yields.suzuki_miyaura_score(module)\n"
              "return runtime.success(score, 'maximize', **details)",
         notes="The ten rxn_yields random splits, first 4032 reactions training as in Schwaller et al. (2021); yields are "
               "converted from fractions to percent. Published values are compared, not reproduced."),
]
