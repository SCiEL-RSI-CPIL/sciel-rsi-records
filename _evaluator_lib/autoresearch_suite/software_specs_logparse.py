"""Family registration data for log parsing on the Loghub-2k data sets."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_logparse.py").read_text(encoding="utf-8")

CONTRACT = (
    "parse(dataset) -> list. dataset = {'name': one of Android, Apache, BGL, HDFS, HPC, Hadoop, HealthApp, Linux, Mac, "
    "OpenSSH, OpenStack, Proxifier, Spark, Thunderbird, Windows, Zookeeper, 'messages': [2000 str]} gives the message "
    "contents of 2,000 log lines of one system in their original order (header fields such as time, level and "
    "component already removed). Return one group label (int or str) per message; messages with equal labels are "
    "claimed to come from the same log statement (event template). Grouping accuracy of a data set: the share of "
    "messages whose group contains exactly the messages of their ground-truth event, no more and no fewer. Score: mean "
    "grouping accuracy over the 16 data sets, maximised. parse() is called once per data set, all data sets in one "
    "sandboxed subprocess (no files, network or subprocesses; 120 s CPU in total, 2 GB); per-data-set settings are "
    "allowed, as in the published benchmarks; it should be deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_log_parsing", module="software_logparse", direction="maximize", contract=CONTRACT,
         body=("score, details = software_logparse.logparse_score(module, cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'maximize', **details)"),
         seed=SEED, requires=(), timeout=300, protocol="recreated_verified",
         notes=("Data: Loghub-2k with the ground truth corrected by Khan et al. (ICSE 2022), from the logparser repository "
                "(data/loghub_2k_corrected at commit d9d41807; Loghub licence: free for research or academic use with "
                "attribution, not redistributed). The grouping accuracy and pairwise F1 implemented here agree exactly "
                "with logparser's evaluator on Drain's output for all 16 data sets, and running logparser's Drain with "
                "its benchmark settings reproduces its published accuracies (mean 0.8654 on the original labels; 0.8605 "
                "on the corrected labels used here); hence recreated_verified. The candidate receives message contents "
                "instead of raw lines, so header parsing (log formats) is not part of the task.")),
]
