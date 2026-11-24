"""Family registration data for the register-coalescing tasks (Appel-George Optimal Coalescing Challenge)."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_coalesce.py").read_text(encoding="utf-8")

CONTRACT = (
    "coalesce(problem) -> list of int. problem = {'name': str, 'nodes': N, 'registers': K (6 in every instance), "
    "'interference': [[i, j], ...], 'affinities': [[i, j, w], ...]} with nodes numbered 0..N-1: nodes 0..K-1 are "
    "machine registers and node i < K must get colour i; every other node interferes with fewer than K nodes, so a "
    "legal colouring always exists; affinities are move-related pairs with positive integer weights. Return N Python "
    "ints in 0..K-1 such that no interference pair shares a colour. Cost of an instance: total weight of the affinity "
    "pairs whose two nodes get different colours. Score: mean over the task's instances of cost divided by the "
    "instance's total affinity weight (the share of move weight not coalesced), minimised; 0 means every move is "
    "coalesced. An illegal colouring of any instance makes the evaluation invalid. coalesce() is called once per "
    "instance, all instances in one sandboxed subprocess (no files, network or subprocesses; 120 s CPU in total, "
    "3 GB); it should be deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_coalescing", module="software_coalesce", direction="minimize", contract=CONTRACT,
         body=("score, details = software_coalesce.coalesce_score(module, P['group'], cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'minimize', group=P['group'], **details)"),
         seed=SEED, requires=("py:numpy",), timeout=300, protocol="recreated_verified",
         notes=("Instances are the 474 graphs of the Appel-George Optimal Coalescing Challenge, split by size "
                "(fewer than 3000 nodes, 452 instances; at least 3000 nodes, 22 instances). Duplicate pairs are merged "
                "and self-affinities dropped, which leaves every colouring's cost unchanged. The evaluator's cost "
                "function reproduces the challenge checker's published costs of all 474 Grund-Hack ILP solutions, and "
                "the published iterated-register-coalescing and optimistic-coalescing solution sets validate; hence "
                "recreated_verified. The mean uncoalesced weight share is this dataset's aggregate; the challenge "
                "itself scores instances separately. Published solvers had no CPU limit comparable to the sandbox's.")),
]
