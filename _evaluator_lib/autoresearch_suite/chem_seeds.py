"""Seed programs of the chemistry and materials research collection (simple, valid, improvable baselines).

Registered through chem_specs.py; each string becomes the EVOLVE-BLOCK of a generated initial_program.py.
"""

CLUSTER_SEED = '''import numpy as np
from autoresearch_suite.chem_clusters import relax


def construct(instance):
    """Best of four random compact starting clusters, each relaxed locally (a weak but valid seed)."""
    size = instance["n"]
    potential = instance["potential"]
    parameter = instance.get("rho", instance.get("kind"))
    spacing = {"morse": 1.0, "sutton_chen": 0.72, "dzugutov": 1.1}[potential]
    rng = np.random.default_rng(size)
    radius = spacing * size ** (1.0 / 3.0) * 0.75
    best = None
    for _ in range(4):
        points = []
        while len(points) < size:
            p = rng.uniform(-radius, radius, 3)
            if np.linalg.norm(p) <= radius and all(np.linalg.norm(p - q) >= 0.8 * spacing for q in points):
                points.append(p)
        energy, positions = relax(np.array(points), potential, parameter)
        if best is None or energy < best[0]:
            best = (energy, positions)
    return best[1]
'''

CONFORMER_SEED = '''import numpy as np


def conformer(molecule):
    """ETKDGv3 embedding of 20 conformers, MMFF94 minimisation, lowest-energy conformer returned."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(molecule["smiles"]))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=20, params=params))
    energies = [energy for _, energy in AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=10000, mmffVariant="MMFF94")]
    best = int(np.argmin(energies))
    return mol.GetConformer(ids[best]).GetPositions()
'''

ADME_SEED = '''import numpy as np


def featurize(smiles):
    """1024-bit Morgan (radius 2) fingerprints plus six RDKit descriptors."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            rows.append(np.zeros(1030))
            continue
        descriptors = [Descriptors.MolLogP(mol), Descriptors.TPSA(mol), Descriptors.MolWt(mol),
                       Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol)]
        rows.append(np.concatenate([generator.GetFingerprintAsNumPy(mol).astype(float), descriptors]))
    return np.array(rows)


def predict(train_smiles, train_values, test_smiles, info):
    """Random forest on fingerprints and descriptors (simple baseline)."""
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(featurize(train_smiles), np.asarray(train_values, dtype=float))
    return model.predict(featurize(test_smiles)).tolist()
'''

MATBENCH_COMPOSITION_SEED = '''import numpy as np


def element_table():
    """Six elemental properties from RDKit's periodic table, indexed by symbol."""
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    rows = {}
    for z in range(1, 104):
        symbol = table.GetElementSymbol(z)
        rows[symbol] = [z, table.GetAtomicWeight(z), table.GetRcovalent(z), table.GetRvdw(z), table.GetNOuterElecs(z),
                        table.GetDefaultValence(z)]
    return rows


def composition_features(composition, table):
    """Fraction-weighted mean, minimum, maximum and spread of the elemental properties."""
    elements = sorted(composition)
    amounts = np.array([composition[e] for e in elements], dtype=float)
    weights = amounts / amounts.sum()
    props = np.array([table[e] for e in elements], dtype=float)
    mean = weights @ props
    spread = np.sqrt(weights @ (props - mean) ** 2)
    return np.concatenate([mean, props.min(0), props.max(0), spread, [len(elements)]])


def fit_predict(train_inputs, train_targets, test_inputs, info):
    """Random forest on composition statistics (simple baseline)."""
    from sklearn.ensemble import RandomForestRegressor
    table = element_table()
    X = np.array([composition_features(x["composition"], table) for x in train_inputs])
    Xt = np.array([composition_features(x["composition"], table) for x in test_inputs])
    model = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(X, np.asarray(train_targets, dtype=float))
    return model.predict(Xt).tolist()
'''

MATBENCH_STRUCTURE_SEED = '''import numpy as np


def element_table():
    """Six elemental properties from RDKit's periodic table, indexed by symbol."""
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    rows = {}
    for z in range(1, 104):
        symbol = table.GetElementSymbol(z)
        rows[symbol] = [z, table.GetAtomicWeight(z), table.GetRcovalent(z), table.GetRvdw(z), table.GetNOuterElecs(z),
                        table.GetDefaultValence(z)]
    return rows


def structure_features(structure, table):
    """Composition statistics plus density, volume per atom, cell shape and nearest-neighbour distances."""
    lattice = np.asarray(structure["lattice"], dtype=float)
    frac = np.asarray(structure["frac_coords"], dtype=float)
    species = structure["species"]
    props = np.array([table[s] for s in species], dtype=float)
    mean = props.mean(0)
    spread = props.std(0)
    volume = abs(np.linalg.det(lattice))
    mass = props[:, 1].sum()
    lengths = np.linalg.norm(lattice, axis=1)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)
    cart = frac @ lattice
    images = (frac[None, :, None, :] + shifts[None, None, :, :] - frac[:, None, None, :]) @ lattice
    distances = np.linalg.norm(images, axis=-1).reshape(len(species), -1)
    distances[distances < 1e-8] = np.inf
    nearest = distances.min(1)
    return np.concatenate([mean, props.min(0), props.max(0), spread,
                           [len(set(species)), len(species), volume / len(species), mass / volume,
                            lengths.min(), lengths.max(), nearest.mean(), nearest.min(), nearest.max(), np.ptp(cart[:, 2])]])


def fit_predict(train_inputs, train_targets, test_inputs, info):
    """Random forest on composition and simple structure statistics (simple baseline)."""
    from sklearn.ensemble import RandomForestRegressor
    table = element_table()
    X = np.array([structure_features(x, table) for x in train_inputs])
    Xt = np.array([structure_features(x, table) for x in test_inputs])
    model = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(X, np.asarray(train_targets, dtype=float))
    return model.predict(Xt).tolist()
'''

BUCHWALD_HARTWIG_SEED = '''import numpy as np

COMPONENTS = ("aryl_halide", "ligand", "base", "additive")


def featurize(reactions):
    """Concatenated 256-bit Morgan fingerprints (radius 2) of the four varied components."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    cache = {}

    def bits(smiles):
        if smiles not in cache:
            cache[smiles] = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles)).astype(float)
        return cache[smiles]
    return np.array([np.concatenate([bits(r[c]) for c in COMPONENTS]) for r in reactions])


def predict_yields(train_reactions, train_yields, test_reactions, info):
    """Random forest on component fingerprints (simple baseline); yields in percent."""
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(featurize(train_reactions), np.asarray(train_yields, dtype=float))
    return np.clip(model.predict(featurize(test_reactions)), 0.0, 100.0).tolist()
'''

SUZUKI_MIYAURA_SEED = '''import numpy as np


def featurize(reactions):
    """Summed 512-bit Morgan count fingerprints (radius 2) of the molecules left of '>>' in each reaction SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    cache = {}
    rows = []
    for reaction in reactions:
        left = reaction["reaction_smiles"].split(">>")[0]
        if left not in cache:
            mol = Chem.MolFromSmiles(left)
            cache[left] = generator.GetCountFingerprintAsNumPy(mol).astype(float)
        rows.append(cache[left])
    return np.array(rows)


def predict_yields(train_reactions, train_yields, test_reactions, info):
    """Random forest on reactant-side count fingerprints (simple baseline); yields in percent."""
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(featurize(train_reactions), np.asarray(train_yields, dtype=float))
    return np.clip(model.predict(featurize(test_reactions)), 0.0, 100.0).tolist()
'''

MATBENCH_CLASSIFICATION_SEED = '''import numpy as np


def element_table():
    """Six elemental properties from RDKit's periodic table, indexed by symbol."""
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    rows = {}
    for z in range(1, 104):
        symbol = table.GetElementSymbol(z)
        rows[symbol] = [z, table.GetAtomicWeight(z), table.GetRcovalent(z), table.GetRvdw(z), table.GetNOuterElecs(z),
                        table.GetDefaultValence(z)]
    return rows


def composition_features(composition, table):
    """Fraction-weighted mean, minimum, maximum and spread of the elemental properties."""
    elements = sorted(composition)
    amounts = np.array([composition[e] for e in elements], dtype=float)
    weights = amounts / amounts.sum()
    props = np.array([table[e] for e in elements], dtype=float)
    mean = weights @ props
    spread = np.sqrt(weights @ (props - mean) ** 2)
    return np.concatenate([mean, props.min(0), props.max(0), spread, [len(elements)]])


def fit_predict(train_inputs, train_targets, test_inputs, info):
    """Random-forest metal/non-metal labels (0/1) from composition statistics (simple baseline)."""
    from sklearn.ensemble import RandomForestClassifier
    table = element_table()
    X = np.array([composition_features(x["composition"], table) for x in train_inputs])
    Xt = np.array([composition_features(x["composition"], table) for x in test_inputs])
    model = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=0)
    model.fit(X, np.asarray(train_targets, dtype=int))
    return [int(label) for label in model.predict(Xt)]
'''
