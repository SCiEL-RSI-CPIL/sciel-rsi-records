"""Combinatorial-optimization heuristic-design families (recreated protocols).

Each family defines a documented candidate contract in the style of FunSearch,
EoH, ReEvo and LLM4AD (a small heuristic function that the search evolves), a
deterministic instance generator seeded per task, and a scorer. Instances are
generated locally and are **not** the papers' benchmark instances, so scores
are comparable between runs of this suite, not with published numbers. Where a
paper's contract is known it is followed (``priority(item, bins)`` for online
bin packing, ``select_next_node`` for constructive TSP/CVRP, ``heuristics(...)``
for ACO, ``update_edge_distance`` for guided local search).
"""
from __future__ import annotations

import copy
import itertools
import math

import numpy as np

from .runtime import CandidateError, require


def rng_for(seed):
    return np.random.default_rng(seed)


def _call(function, *args):
    try:
        return function(*args)
    except CandidateError:
        raise
    except Exception as error:  # noqa: BLE001
        raise CandidateError(f"candidate heuristic raised {type(error).__name__}: {error}") from None


# ---------------------------------------------------------------------------
# Online bin packing (FunSearch / EoH / MCTS-AHD / ReEvo / MEoH / EoH-S / RedAHD / HSEvo)
# ---------------------------------------------------------------------------

def weibull_bin_packing_instances(n_instances=5, n_items=1000, capacity=100, seed=0):
    """Weibull(k=3, scale=45) item sizes rounded up and clipped to [1, capacity], as in FunSearch."""
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        items = np.clip(np.ceil(rng.weibull(3.0, size=n_items) * 45.0), 1, capacity).astype(int)
        out.append({"capacity": capacity, "items": items.tolist(), "num_items": n_items})
    return out


def online_bin_packing_score(priority, instances):
    """Mean excess of bins used over the L1 lower bound (percent). Lower is better."""
    excess = []
    for instance in instances:
        capacity, items = instance["capacity"], instance["items"]
        bins = np.full(len(items), float(capacity))
        for item in items:
            valid = np.nonzero(bins - item >= 0)[0]
            require(len(valid) > 0, "no bin can hold an item (internal error)")
            scores = np.asarray(_call(priority, float(item), bins[valid]), dtype=float).ravel()
            require(scores.shape == (len(valid),), f"priority must return one score per valid bin ({len(valid)}), got shape {scores.shape}")
            require(np.all(np.isfinite(scores)), "priority returned NaN or infinite scores")
            best = valid[int(np.argmax(scores))]
            bins[best] -= item
        used = int(np.sum(bins != capacity))
        lower = math.ceil(sum(items) / capacity)
        excess.append((used - lower) / lower * 100.0)
    return float(np.mean(excess))


# ---------------------------------------------------------------------------
# Constructive TSP / CVRP / knapsack (EoH / LLM4AD / MCTS-AHD / AEL / MEoH)
# ---------------------------------------------------------------------------

def euclidean_instances(n_instances, n_nodes, seed, dim=2):
    rng = rng_for(seed)
    return [rng.random((n_nodes, dim)) for _ in range(n_instances)]


def distance_matrix(points):
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def tour_length(points, tour):
    d = distance_matrix(points)
    return float(sum(d[tour[i - 1], tour[i]] for i in range(len(tour))))


def tsp_constructive_score(select_next_node, instances):
    """Mean tour length of the nearest-neighbourhood construction driven by the candidate.

    Contract (LLM4AD/EoH): ``select_next_node(current_node, destination_node,
    unvisited_nodes, distance_matrix) -> int`` where ``unvisited_nodes`` is a
    numpy array of node ids.
    """
    lengths = []
    for points in instances:
        n = len(points)
        d = distance_matrix(points)
        route = [0]
        unvisited = set(range(1, n))
        current = 0
        while unvisited:
            candidates = np.array(sorted(unvisited))
            nxt = _call(select_next_node, current, 0, candidates, d.copy())
            require(isinstance(nxt, (int, np.integer)) and int(nxt) in unvisited, "select_next_node must return an unvisited node id")
            nxt = int(nxt)
            route.append(nxt)
            unvisited.remove(nxt)
            current = nxt
        lengths.append(tour_length(points, route))
    return float(np.mean(lengths))


def cvrp_instances(n_instances, n_customers, seed, capacity=50):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        coords = rng.random((n_customers + 1, 2))  # node 0 is the depot
        demands = np.concatenate(([0], rng.integers(1, 10, size=n_customers)))
        out.append({"coords": coords, "demands": demands, "capacity": capacity})
    return out


def cvrp_constructive_score(select_next_node, instances):
    """Mean total route length of a capacity-aware construction driven by the candidate.

    Contract (LLM4AD cvrp_construct): ``select_next_node(current_node, depot,
    unvisited_nodes, rest_capacity, demands, distance_matrix) -> int``. Returning
    the depot (0) closes the current route.
    """
    totals = []
    for instance in instances:
        coords, demands, capacity = instance["coords"], instance["demands"], instance["capacity"]
        d = distance_matrix(coords)
        unvisited = set(range(1, len(coords)))
        current, rest, total = 0, capacity, 0.0
        steps = 0
        while unvisited:
            feasible = np.array(sorted(i for i in unvisited if demands[i] <= rest))
            if len(feasible) == 0:
                total += d[current, 0]
                current, rest = 0, capacity
                continue
            nxt = _call(select_next_node, current, 0, feasible, rest, demands.copy(), d.copy())
            require(isinstance(nxt, (int, np.integer)), "select_next_node must return an integer node id")
            nxt = int(nxt)
            if nxt == 0:
                require(current != 0, "returned to the depot while already there")
                total += d[current, 0]
                current, rest = 0, capacity
            else:
                require(nxt in unvisited and demands[nxt] <= rest, "select_next_node must return a feasible unvisited customer")
                total += d[current, nxt]
                rest -= demands[nxt]
                unvisited.remove(nxt)
                current = nxt
            steps += 1
            require(steps < 10 * len(coords), "construction did not terminate")
        total += d[current, 0]
        totals.append(total)
    return float(np.mean(totals))


def knapsack_instances(n_instances, n_items, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        weights = rng.random(n_items)
        values = rng.random(n_items)
        out.append({"weights": weights, "values": values, "capacity": 12.5})
    return out


def knapsack_constructive_score(select_next_item, instances):
    """Mean total value of a greedy construction driven by the candidate. Higher is better.

    Contract (MCTS-AHD kp_construct): ``select_next_item(remaining_capacity,
    remaining_weights, remaining_values) -> int`` returns the index (into the
    remaining arrays) of the next item to pack or -1 to stop.
    """
    totals = []
    for instance in instances:
        weights, values, capacity = instance["weights"].copy(), instance["values"].copy(), instance["capacity"]
        value = 0.0
        while len(weights):
            fits = weights <= capacity
            if not np.any(fits):
                break
            index = _call(select_next_item, float(capacity), weights[fits], values[fits])
            require(isinstance(index, (int, np.integer)), "select_next_item must return an integer index or -1")
            index = int(index)
            if index < 0:
                break
            require(0 <= index < int(np.sum(fits)), "index out of range of the feasible items")
            real = np.nonzero(fits)[0][index]
            capacity -= weights[real]
            value += values[real]
            weights = np.delete(weights, real)
            values = np.delete(values, real)
        totals.append(value)
    return float(np.mean(totals))


# ---------------------------------------------------------------------------
# Guided local search for TSP (EoH / ReEvo / HSEvo / MCTS-AHD / CodeEvolve)
# ---------------------------------------------------------------------------

def _two_opt(tour, d, max_passes=50):
    n = len(tour)
    tour = list(tour)
    improved, passes = True, 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(1, n - 2):
            a, b = tour[i - 1], tour[i]
            for j in range(i + 1, n - 1):
                c, e = tour[j], tour[j + 1]
                delta = d[a, c] + d[b, e] - d[a, b] - d[c, e]
                if delta < -1e-12:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
                    b = tour[i]
    return tour


def _nearest_neighbour(d):
    n = len(d)
    tour, seen = [0], {0}
    while len(tour) < n:
        last = tour[-1]
        nxt = min((j for j in range(n) if j not in seen), key=lambda j: d[last, j])
        tour.append(nxt)
        seen.add(nxt)
    return tour


def tsp_gls_score(update_edge_distance, instances, iterations=30):
    """Mean tour length after guided local search with the candidate's penalty rule.

    Contract (EoH tsp_gls): ``update_edge_distance(edge_distance, local_opt_tour,
    edge_n_used) -> new_edge_distance`` returns a perturbed distance matrix used
    by the next 2-opt pass; the real distance decides the reported length.
    """
    lengths = []
    for points in instances:
        d = distance_matrix(points)
        n = len(points)
        tour = _two_opt(_nearest_neighbour(d), d)
        best_tour, best_len = list(tour), tour_length(points, tour)
        edge_used = np.zeros((n, n))
        for _ in range(iterations):
            for i in range(n):
                a, b = tour[i - 1], tour[i]
                edge_used[a, b] += 1
                edge_used[b, a] += 1
            guided = np.asarray(_call(update_edge_distance, d.copy(), np.array(tour), edge_used.copy()), dtype=float)
            require(guided.shape == d.shape and np.all(np.isfinite(guided)), "update_edge_distance must return a finite matrix of the same shape")
            tour = _two_opt(tour, guided, max_passes=10)
            tour = _two_opt(tour, d, max_passes=10)
            length = tour_length(points, tour)
            if length < best_len:
                best_tour, best_len = list(tour), length
        lengths.append(best_len)
    return float(np.mean(lengths))


# ---------------------------------------------------------------------------
# Ant colony optimization families (ReEvo / MCTS-AHD / HSEvo)
# ---------------------------------------------------------------------------

def _aco_tsp(heuristic, d, n_ants=20, n_iterations=30, alpha=1.0, beta=1.0, decay=0.9, seed=0):
    rng = rng_for(seed)
    n = len(d)
    pheromone = np.ones((n, n))
    heuristic = np.where(heuristic > 0, heuristic, 1e-9)
    best = math.inf
    for _ in range(n_iterations):
        tours, costs = [], []
        for _ in range(n_ants):
            tour = [0]
            visited = np.zeros(n, dtype=bool)
            visited[0] = True
            for _ in range(n - 1):
                cur = tour[-1]
                probs = (pheromone[cur] ** alpha) * (heuristic[cur] ** beta)
                probs[visited] = 0
                total = probs.sum()
                if total <= 0:
                    choices = np.nonzero(~visited)[0]
                    nxt = int(rng.choice(choices))
                else:
                    nxt = int(rng.choice(n, p=probs / total))
                tour.append(nxt)
                visited[nxt] = True
            cost = sum(d[tour[i - 1], tour[i]] for i in range(n))
            tours.append(tour)
            costs.append(cost)
        pheromone *= decay
        idx = int(np.argmin(costs))
        best = min(best, costs[idx])
        for tour, cost in zip(tours, costs):
            for i in range(n):
                pheromone[tour[i - 1], tour[i]] += 1.0 / cost
    return best


def tsp_aco_score(heuristics, instances, **kw):
    """Mean best tour length from ACO driven by the candidate's heuristic matrix.

    Contract (ReEvo tsp_aco): ``heuristics(distance_matrix) -> matrix`` of
    attractiveness scores (larger = more attractive), same shape as the input.
    """
    out = []
    for k, points in enumerate(instances):
        d = distance_matrix(points)
        h = np.asarray(_call(heuristics, d.copy()), dtype=float)
        require(h.shape == d.shape and np.all(np.isfinite(h)), "heuristics must return a finite matrix of the same shape as the distance matrix")
        out.append(_aco_tsp(h, d, seed=k, **kw))
    return float(np.mean(out))


def _aco_cvrp(heuristic, d, demands, capacity, n_ants=20, n_iterations=30, seed=0):
    rng = rng_for(seed)
    n = len(d)
    pheromone = np.ones((n, n))
    heuristic = np.where(heuristic > 0, heuristic, 1e-9)
    best = math.inf
    for _ in range(n_iterations):
        routes_costs = []
        for _ in range(n_ants):
            visited = np.zeros(n, dtype=bool)
            visited[0] = True
            cur, rest, cost = 0, capacity, 0.0
            while not visited.all():
                mask = (~visited) & (demands <= rest)
                if not mask.any():
                    cost += d[cur, 0]
                    cur, rest = 0, capacity
                    continue
                probs = pheromone[cur] * heuristic[cur]
                probs[~mask] = 0
                total = probs.sum()
                nxt = int(rng.choice(n, p=probs / total)) if total > 0 else int(rng.choice(np.nonzero(mask)[0]))
                cost += d[cur, nxt]
                rest -= demands[nxt]
                visited[nxt] = True
                cur = nxt
            cost += d[cur, 0]
            routes_costs.append(cost)
        pheromone *= 0.9
        best = min(best, min(routes_costs))
        pheromone += 1.0 / min(routes_costs)  # global reinforcement (simplified)
    return best


def cvrp_aco_score(heuristics, instances, **kw):
    """Mean best CVRP cost from ACO driven by ``heuristics(distance_matrix, coordinates, demands, capacity)``."""
    out = []
    for k, instance in enumerate(instances):
        coords, demands, capacity = instance["coords"], instance["demands"], instance["capacity"]
        d = distance_matrix(coords)
        h = np.asarray(_call(heuristics, d.copy(), coords.copy(), demands.astype(float).copy(), float(capacity)), dtype=float)
        require(h.shape == d.shape and np.all(np.isfinite(h)), "heuristics must return a finite matrix of the same shape as the distance matrix")
        out.append(_aco_cvrp(h, d, demands, capacity, seed=k, **kw))
    return float(np.mean(out))


def orienteering_instances(n_instances, n_nodes, seed, max_len=3.0):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        coords = rng.random((n_nodes, 2))
        prizes = rng.random(n_nodes)
        prizes[0] = 0.0
        out.append({"coords": coords, "prizes": prizes, "max_len": max_len})
    return out


def orienteering_aco_score(heuristics, instances, n_ants=20, n_iterations=30):
    """Mean best collected prize from ACO driven by ``heuristics(prizes, distance_matrix, max_len)``. Higher is better."""
    out = []
    for k, instance in enumerate(instances):
        coords, prizes, max_len = instance["coords"], instance["prizes"], instance["max_len"]
        d = distance_matrix(coords)
        h = np.asarray(_call(heuristics, prizes.copy(), d.copy(), float(max_len)), dtype=float)
        require(h.shape == d.shape and np.all(np.isfinite(h)), "heuristics must return a finite matrix of the same shape as the distance matrix")
        h = np.where(h > 0, h, 1e-9)
        rng = rng_for(k)
        n = len(d)
        pheromone = np.ones((n, n))
        best = 0.0
        for _ in range(n_iterations):
            results = []
            for _ in range(n_ants):
                visited = np.zeros(n, dtype=bool)
                visited[0] = True
                cur, used, prize = 0, 0.0, 0.0
                while True:
                    mask = (~visited) & (used + d[cur] + d[:, 0] <= max_len)
                    if not mask.any():
                        break
                    probs = pheromone[cur] * h[cur]
                    probs[~mask] = 0
                    total = probs.sum()
                    nxt = int(rng.choice(n, p=probs / total)) if total > 0 else int(rng.choice(np.nonzero(mask)[0]))
                    used += d[cur, nxt]
                    prize += prizes[nxt]
                    visited[nxt] = True
                    cur = nxt
                results.append(prize)
            pheromone *= 0.9
            best = max(best, max(results))
            pheromone += max(results) / 10.0
        out.append(best)
    return float(np.mean(out))


def mkp_instances(n_instances, n_items, n_constraints, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        prizes = rng.random(n_items)
        weights = rng.random((n_constraints, n_items))
        out.append({"prizes": prizes, "weights": weights, "capacities": np.full(n_constraints, n_items * 0.25)})
    return out


def mkp_aco_score(heuristics, instances, n_ants=20, n_iterations=30):
    """Mean best prize of multi-dimensional knapsack from ACO driven by ``heuristics(prizes, weights)``. Higher is better."""
    out = []
    for k, instance in enumerate(instances):
        prizes, weights, caps = instance["prizes"], instance["weights"], instance["capacities"]
        h = np.asarray(_call(heuristics, prizes.copy(), weights.copy()), dtype=float).ravel()
        require(h.shape == prizes.shape and np.all(np.isfinite(h)), "heuristics must return one finite score per item")
        h = np.where(h > 0, h, 1e-9)
        rng = rng_for(k)
        n = len(prizes)
        pheromone = np.ones(n)
        best = 0.0
        for _ in range(n_iterations):
            results = []
            for _ in range(n_ants):
                chosen = np.zeros(n, dtype=bool)
                used = np.zeros(len(caps))
                while True:
                    mask = (~chosen) & np.all(used[:, None] + weights <= caps[:, None], axis=0)
                    if not mask.any():
                        break
                    probs = pheromone * h
                    probs[~mask] = 0
                    total = probs.sum()
                    item = int(rng.choice(n, p=probs / total)) if total > 0 else int(rng.choice(np.nonzero(mask)[0]))
                    chosen[item] = True
                    used += weights[:, item]
                results.append(float(prizes[chosen].sum()))
            pheromone *= 0.9
            best = max(best, max(results))
            pheromone += max(results) / 10.0
        out.append(best)
    return float(np.mean(out))


def offline_bin_packing_instances(n_instances, n_items, seed, capacity=150):
    rng = rng_for(seed)
    return [{"demands": rng.integers(20, 100, size=n_items), "capacity": capacity} for _ in range(n_instances)]


def offline_bin_packing_aco_score(heuristics, instances, n_ants=20, n_iterations=30):
    """Mean best number of bins from ACO driven by ``heuristics(demands, capacity) -> item-item matrix``. Lower is better."""
    out = []
    for k, instance in enumerate(instances):
        demands, capacity = instance["demands"], instance["capacity"]
        n = len(demands)
        h = np.asarray(_call(heuristics, demands.astype(float).copy(), float(capacity)), dtype=float)
        require(h.shape == (n, n) and np.all(np.isfinite(h)), "heuristics must return a finite item-by-item matrix")
        h = np.where(h > 0, h, 1e-9)
        rng = rng_for(k)
        pheromone = np.ones((n, n))
        best = n
        for _ in range(n_iterations):
            results = []
            for _ in range(n_ants):
                remaining = set(range(n))
                bins = 0
                while remaining:
                    bins += 1
                    load = 0
                    cur = None
                    while True:
                        fits = [i for i in remaining if load + demands[i] <= capacity]
                        if not fits:
                            break
                        if cur is None:
                            item = fits[int(rng.integers(len(fits)))]
                        else:
                            probs = np.array([pheromone[cur, i] * h[cur, i] for i in fits])
                            total = probs.sum()
                            item = fits[int(rng.choice(len(fits), p=probs / total))] if total > 0 else fits[int(rng.integers(len(fits)))]
                        load += demands[item]
                        remaining.remove(item)
                        cur = item
                results.append(bins)
            pheromone *= 0.9
            best = min(best, min(results))
            pheromone += 1.0 / min(results)
        out.append(best)
    return float(np.mean(out))


# ---------------------------------------------------------------------------
# Scheduling (EoH flow shop, DGA2D job/flow/open shop, RCPSP, SALBP)
# ---------------------------------------------------------------------------

def flow_shop_instances(n_instances, n_jobs, n_machines, seed):
    rng = rng_for(seed)
    return [rng.integers(1, 100, size=(n_jobs, n_machines)) for _ in range(n_instances)]


def flow_shop_makespan(processing, order):
    n_machines = processing.shape[1]
    end = np.zeros(n_machines)
    for job in order:
        for m in range(n_machines):
            end[m] = max(end[m], end[m - 1] if m else 0) + processing[job, m]
    return float(end[-1])


def flow_shop_score(order_jobs, instances):
    """Mean makespan of the permutation returned by ``order_jobs(processing_times) -> sequence``. Lower is better."""
    out = []
    for processing in instances:
        order = _call(order_jobs, processing.copy())
        order = [int(j) for j in np.asarray(order).ravel()]
        require(sorted(order) == list(range(len(processing))), "order_jobs must return a permutation of all job indices")
        out.append(flow_shop_makespan(processing, order))
    return float(np.mean(out))


def job_shop_instances(n_instances, n_jobs, n_machines, seed, flexible=False, open_shop=False):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        jobs = []
        for _ in range(n_jobs):
            machines = rng.permutation(n_machines)
            ops = []
            for m in machines:
                if flexible:
                    k = int(rng.integers(1, min(3, n_machines) + 1))
                    options = rng.choice(n_machines, size=k, replace=False)
                    ops.append({"machines": {int(mm): int(rng.integers(1, 100)) for mm in options}})
                else:
                    ops.append({"machines": {int(m): int(rng.integers(1, 100))}})
            jobs.append(ops)
        out.append({"jobs": jobs, "n_machines": n_machines, "open_shop": open_shop})
    return out


def job_shop_score(dispatch, instances):
    """Mean makespan of an event-driven schedule driven by the candidate. Lower is better.

    Contract: ``dispatch(ready_operations, time) -> index`` chooses among ready
    operations, each a dict ``{"job", "op", "machine_options": {machine:
    duration}, "remaining_ops", "remaining_work"}`` whose listed machines are
    idle; the chosen operation runs on its cheapest idle machine option unless the
    candidate also returns ``(index, machine)``. Open-shop instances make every
    unscheduled operation of a job ready in any order.
    """
    out = []
    for instance in instances:
        jobs, n_machines, open_shop = instance["jobs"], instance["n_machines"], instance["open_shop"]
        machine_free = [0.0] * n_machines
        job_free = [0.0] * len(jobs)
        done = [set() for _ in jobs]
        remaining_work = [sum(min(op["machines"].values()) for op in job) for job in jobs]
        time_now = 0.0
        total_ops = sum(len(job) for job in jobs)
        scheduled = 0
        guard = 0
        while scheduled < total_ops:
            guard += 1
            require(guard < 20 * total_ops + 100, "schedule did not converge")
            ready = []
            for j, job in enumerate(jobs):
                if job_free[j] > time_now:
                    continue
                candidates = [k for k in range(len(job)) if k not in done[j]] if open_shop else ([len(done[j])] if len(done[j]) < len(job) else [])
                for k in candidates:
                    options = {m: dur for m, dur in job[k]["machines"].items() if machine_free[m] <= time_now}
                    if options:
                        ready.append({"job": j, "op": k, "machine_options": options, "remaining_ops": len(job) - len(done[j]), "remaining_work": remaining_work[j]})
            if not ready:
                future = [t for t in machine_free + job_free if t > time_now]
                require(future, "deadlock in schedule simulation")
                time_now = min(future)
                continue
            choice = _call(dispatch, copy.deepcopy(ready), time_now)
            machine = None
            if isinstance(choice, (tuple, list)) and len(choice) == 2:
                choice, machine = choice
            require(isinstance(choice, (int, np.integer)) and 0 <= int(choice) < len(ready), "dispatch must return a ready-operation index")
            op = ready[int(choice)]
            if machine is None:
                machine = min(op["machine_options"], key=op["machine_options"].get)
            require(machine in op["machine_options"], "dispatch chose a machine that is not an idle option")
            duration = op["machine_options"][machine]
            finish = time_now + duration
            machine_free[machine] = finish
            job_free[op["job"]] = finish
            done[op["job"]].add(op["op"])
            remaining_work[op["job"]] -= min(jobs[op["job"]][op["op"]]["machines"].values())
            scheduled += 1
        out.append(max(machine_free))
    return float(np.mean(out))


def rcpsp_instances(n_instances, n_activities, n_resources, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        durations = rng.integers(1, 10, size=n_activities)
        demands = rng.integers(0, 4, size=(n_activities, n_resources))
        capacities = np.full(n_resources, 6)
        predecessors = [sorted(set(int(p) for p in rng.choice(i, size=min(i, int(rng.integers(0, 3))), replace=False))) if i else [] for i in range(n_activities)]
        out.append({"durations": durations, "demands": demands, "capacities": capacities, "predecessors": predecessors})
    return out


def rcpsp_score(priority, instances):
    """Mean makespan of a serial schedule-generation scheme driven by ``priority(instance) -> scores``. Lower is better."""
    out = []
    for instance in instances:
        durations, demands, caps, preds = instance["durations"], instance["demands"], instance["capacities"], instance["predecessors"]
        n = len(durations)
        scores = np.asarray(_call(priority, copy.deepcopy(instance)), dtype=float).ravel()
        require(scores.shape == (n,) and np.all(np.isfinite(scores)), "priority must return one finite score per activity")
        horizon = int(np.sum(durations)) + 1
        usage = np.zeros((horizon + 1, len(caps)))
        start = [None] * n
        scheduled = set()
        while len(scheduled) < n:
            eligible = [i for i in range(n) if i not in scheduled and all(p in scheduled for p in preds[i])]
            i = max(eligible, key=lambda k: scores[k])
            earliest = max([start[p] + durations[p] for p in preds[i]] + [0])
            t = earliest
            while True:
                if np.all(usage[t:t + durations[i]] + demands[i] <= caps):
                    break
                t += 1
            usage[t:t + durations[i]] += demands[i]
            start[i] = t
            scheduled.add(i)
        out.append(max(start[i] + durations[i] for i in range(n)))
    return float(np.mean(out))


def salbp_instances(n_instances, n_tasks, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        times = rng.integers(1, 20, size=n_tasks)
        preds = [sorted(set(int(p) for p in rng.choice(i, size=min(i, int(rng.integers(0, 2))), replace=False))) if i else [] for i in range(n_tasks)]
        out.append({"times": times, "predecessors": preds, "cycle_time": 40})
    return out


def salbp_score(priority, instances):
    """Mean number of stations opened by a station-oriented assignment driven by ``priority(instance) -> scores``. Lower is better."""
    out = []
    for instance in instances:
        times, preds, cycle = instance["times"], instance["predecessors"], instance["cycle_time"]
        n = len(times)
        scores = np.asarray(_call(priority, {"times": times.copy(), "predecessors": [list(p) for p in preds], "cycle_time": cycle}), dtype=float).ravel()
        require(scores.shape == (n,) and np.all(np.isfinite(scores)), "priority must return one finite score per task")
        assigned = set()
        stations = 0
        while len(assigned) < n:
            stations += 1
            load = 0
            while True:
                eligible = [i for i in range(n) if i not in assigned and all(p in assigned for p in preds[i]) and load + times[i] <= cycle]
                if not eligible:
                    break
                i = max(eligible, key=lambda k: scores[k])
                assigned.add(i)
                load += times[i]
        out.append(stations)
    return float(np.mean(out))


# ---------------------------------------------------------------------------
# Graph problems (MIS, max-cut)
# ---------------------------------------------------------------------------

def graph_instances(n_instances, n_nodes, seed, p=0.15):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        adjacency = np.triu(rng.random((n_nodes, n_nodes)) < p, 1)
        adjacency = adjacency | adjacency.T
        out.append(adjacency)
    return out


def mis_greedy_score(priority, instances):
    """Mean independent-set size from greedy selection by ``priority(adjacency) -> scores``. Higher is better."""
    out = []
    for adjacency in instances:
        n = len(adjacency)
        scores = np.asarray(_call(priority, adjacency.copy()), dtype=float).ravel()
        require(scores.shape == (n,) and np.all(np.isfinite(scores)), "priority must return one finite score per vertex")
        chosen, blocked = [], np.zeros(n, dtype=bool)
        for v in np.argsort(-scores):
            if not blocked[v]:
                chosen.append(int(v))
                blocked[v] = True
                blocked[adjacency[v]] = True
        out.append(len(chosen))
    return float(np.mean(out))


def maxcut_score(partition, instances):
    """Mean cut size of the 0/1 partition returned by ``partition(adjacency) -> labels``. Higher is better."""
    out = []
    for adjacency in instances:
        n = len(adjacency)
        labels = np.asarray(_call(partition, adjacency.copy())).ravel()
        require(labels.shape == (n,) and set(np.unique(labels)).issubset({0, 1}), "partition must return a 0/1 label per vertex")
        cut = int(np.sum(adjacency[np.ix_(labels == 0, labels == 1)]))
        out.append(cut)
    return float(np.mean(out))


# ---------------------------------------------------------------------------
# Additive combinatorics (FunSearch cap sets, no-isosceles sets)
# ---------------------------------------------------------------------------

def cap_set_greedy(priority, n):
    """Build a cap set in Z_3^n greedily by candidate priority (FunSearch contract ``priority(vector, n) -> float``)."""
    vectors = list(itertools.product(range(3), repeat=n))
    scores = np.array([float(_call(priority, v, n)) for v in vectors])
    require(np.all(np.isfinite(scores)), "priority returned a nonfinite score")
    chosen = set()
    for idx in np.argsort(-scores, kind="stable"):
        v = vectors[idx]
        ok = True
        for u in chosen:
            third = tuple((-a - b) % 3 for a, b in zip(u, v))
            if third in chosen:
                ok = False
                break
        if ok:
            chosen.add(v)
    return len(chosen)


def verify_cap_set(vectors, n):
    pts = {tuple(int(x) for x in v) for v in vectors}
    require(len(pts) == len(vectors), "duplicate vectors")
    require(all(len(v) == n and all(x in (0, 1, 2) for x in v) for v in pts), f"vectors must lie in {{0,1,2}}^{n}")
    for a, b in itertools.combinations(pts, 2):
        require(tuple((-x - y) % 3 for x, y in zip(a, b)) not in pts, "three vectors sum to zero (line)")
    return len(pts)


def no_isosceles_size(points, n):
    """Size of a subset of the n x n grid with no isosceles triangle (any three points with two equal distances)."""
    pts = {(int(x), int(y)) for x, y in points}
    require(len(pts) == len(points), "duplicate points")
    require(all(0 <= x < n and 0 <= y < n for x, y in pts), f"points must lie in the {n} x {n} grid")
    plist = sorted(pts)
    for a, b, c in itertools.combinations(plist, 3):
        d1 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
        d2 = (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2
        d3 = (b[0] - c[0]) ** 2 + (b[1] - c[1]) ** 2
        require(not (d1 == d2 or d1 == d3 or d2 == d3), f"points {a}, {b}, {c} form an isosceles triangle")
    return len(pts)


def no_isosceles_maximal(points, n):
    """Size of a maximal no-isosceles set (no grid point can be added). Lower is better."""
    size = no_isosceles_size(points, n)
    pts = {(int(x), int(y)) for x, y in points}
    for x in range(n):
        for y in range(n):
            if (x, y) in pts:
                continue
            try:
                no_isosceles_size(list(pts | {(x, y)}), n)
            except CandidateError:
                continue
            raise CandidateError(f"the set is not maximal: point ({x}, {y}) can be added")
    return size


# ---------------------------------------------------------------------------
# SAT (portable reference)
# ---------------------------------------------------------------------------

def sat_instances(n_instances, n_vars, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        truth = rng.random(n_vars) < 0.5
        clauses = []
        for _ in range(4 * n_vars):
            variables = rng.choice(n_vars, size=3, replace=False)
            clause = [int(v + 1) * int(rng.choice([-1, 1])) for v in variables]
            if not any(truth[abs(l) - 1] == (l > 0) for l in clause):
                clause[0] *= -1
            clauses.append(clause)
        out.append({"n": n_vars, "clauses": clauses})
    return out


def sat_score(solve, instances):
    """Fraction of instances satisfied by ``solve(instance) -> list of booleans``. Higher is better."""
    solved = 0
    for instance in instances:
        assignment = _call(solve, {"n": instance["n"], "clauses": [list(c) for c in instance["clauses"]]})
        assignment = list(assignment)
        require(len(assignment) == instance["n"], "assignment must have one boolean per variable")
        if all(any(bool(assignment[abs(l) - 1]) == (l > 0) for l in clause) for clause in instance["clauses"]):
            solved += 1
    return solved / len(instances)


# ---------------------------------------------------------------------------
# Narrow admissible tuples (FunSearch)
# ---------------------------------------------------------------------------

def _primes_up_to(n):
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return [int(p) for p in np.nonzero(sieve)[0]]


def admissible_tuple_size(values, n):
    """Size of an admissible tuple inside [0, n]: for every prime p <= k the tuple misses a residue class mod p. Higher is better."""
    try:
        points = sorted({int(v) for v in values})
    except (TypeError, ValueError) as error:
        raise CandidateError(f"the tuple must contain integers: {error}") from None
    require(points and all(0 <= v <= n for v in points), f"all elements must lie in [0, {n}]")
    k = len(points)
    for p in _primes_up_to(k):
        require(len({v % p for v in points}) < p, f"the tuple covers every residue class modulo {p}")
    return k


# ---------------------------------------------------------------------------
# Three-dimensional bin packing and container loading (DGA2D)
# ---------------------------------------------------------------------------

def box_instances(n_instances, n_boxes, seed, container=(100, 100, 100)):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        boxes = rng.integers(10, 50, size=(n_boxes, 3)).tolist()
        out.append({"boxes": [[int(v) for v in b] for b in boxes], "container": list(container)})
    return out


def _check_placements(placements, boxes, container, *, allow_rotations=True):
    """Validate placements [(bin, x, y, z, w, h, d)] against the boxes; returns bins used and filled volume."""
    require(isinstance(placements, (list, tuple)) and len(placements) == len(boxes), "return one placement per box, in box order")
    W, H, D = container
    parsed = []
    for i, (p, box) in enumerate(zip(placements, boxes)):
        require(len(p) == 7, "each placement is (bin, x, y, z, w, h, d)")
        b, x, y, z, w, h, d = (int(p[0]),) + tuple(float(v) for v in p[1:])
        require(math.isfinite(float(p[0])) and float(p[0]) == b, "bin labels must be finite integers")
        require(all(math.isfinite(v) for v in (x, y, z, w, h, d)), "placement coordinates and dimensions must be finite")
        dimensions = [float(v) for v in box]
        if allow_rotations:
            require(sorted([w, h, d]) == sorted(dimensions), f"box {i} dimensions must be a rotation of {box}")
        else:
            require([w, h, d] == dimensions, f"box {i} must keep its original orientation {box}")
        require(b >= 0 and x >= -1e-9 and y >= -1e-9 and z >= -1e-9 and x + w <= W + 1e-9 and y + h <= H + 1e-9 and z + d <= D + 1e-9, f"box {i} lies outside its container")
        parsed.append((b, x, y, z, w, h, d))
    for (b1, x1, y1, z1, w1, h1, d1), (b2, x2, y2, z2, w2, h2, d2) in itertools.combinations(parsed, 2):
        if b1 == b2 and x1 < x2 + w2 - 1e-9 and x2 < x1 + w1 - 1e-9 and y1 < y2 + h2 - 1e-9 and y2 < y1 + h1 - 1e-9 and z1 < z2 + d2 - 1e-9 and z2 < z1 + d1 - 1e-9:
            raise CandidateError("two boxes overlap inside the same container")
    bins = len({p[0] for p in parsed})
    volume = sum(p[4] * p[5] * p[6] for p in parsed)
    return bins, volume


def bin_packing_3d_score(pack, instances):
    """DGA2D fixed-orientation B + 0.1(1 - last-bin utilization); lower is better.

    Local bin labels need not be consecutive; the largest label is the last bin.
    """
    counts = []
    for inst in instances:
        placements = _call(pack, [list(b) for b in inst["boxes"]], tuple(inst["container"]))
        bins, _ = _check_placements(placements, inst["boxes"], inst["container"], allow_rotations=False)
        last_bin = max(int(p[0]) for p in placements)
        last_volume = sum(math.prod(float(v) for v in p[4:]) for p in placements if int(p[0]) == last_bin)
        utilization = last_volume / math.prod(inst["container"])
        counts.append(bins + 0.1 * (1.0 - utilization))
    return float(np.mean(counts))


def container_loading_score(load, instances):
    """Mean fraction of the single container's volume filled by ``load(boxes, container) -> placements`` (bin index -1 = not loaded). Higher is better."""
    fractions = []
    for inst in instances:
        placements = _call(load, [list(b) for b in inst["boxes"]], tuple(inst["container"]))
        require(isinstance(placements, (list, tuple)) and len(placements) == len(inst["boxes"]), "return one placement per box (bin -1 to leave a box out)")
        loaded = [(p, b) for p, b in zip(placements, inst["boxes"]) if int(p[0]) >= 0]
        require(all(int(p[0]) == 0 for p, _ in loaded), "container loading uses a single container (bin 0)")
        _, volume = _check_placements([p for p, _ in loaded], [b for _, b in loaded], inst["container"]) if loaded else (0, 0.0)
        W, H, D = inst["container"]
        fractions.append(volume / (W * H * D))
    return float(np.mean(fractions))


# ---------------------------------------------------------------------------
# Capacitated facility location (A2DEPT)
# ---------------------------------------------------------------------------

def facility_location_instances(n_instances, n_facilities, n_customers, seed):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        f = rng.random((n_facilities, 2))
        c = rng.random((n_customers, 2))
        demands = rng.integers(5, 36, size=n_customers)
        capacities = rng.integers(int(demands.sum() / n_facilities * 1.5), int(demands.sum() / n_facilities * 3.0) + 1, size=n_facilities)
        open_cost = rng.uniform(50, 150, size=n_facilities)
        assign_cost = 100 * np.linalg.norm(c[:, None, :] - f[None, :, :], axis=2)
        out.append({"demands": demands, "capacities": capacities, "open_cost": open_cost, "assign_cost": assign_cost})
    return out


def facility_location_score(assign, instances):
    """Mean total cost of ``assign(demands, capacities, open_cost, assign_cost) -> facility index per customer``. Lower is better."""
    costs = []
    for inst in instances:
        a = _call(assign, inst["demands"].copy(), inst["capacities"].copy(), inst["open_cost"].copy(), inst["assign_cost"].copy())
        a = np.asarray(a).ravel()
        n_c, n_f = inst["assign_cost"].shape
        require(a.shape == (n_c,) and np.issubdtype(a.dtype, np.integer) and np.all((a >= 0) & (a < n_f)), "return one facility index per customer")
        load = np.bincount(a, weights=inst["demands"], minlength=n_f)
        require(np.all(load <= inst["capacities"] + 1e-9), "a facility's capacity is exceeded")
        opened = np.unique(a)
        costs.append(float(inst["open_cost"][opened].sum() + inst["assign_cost"][np.arange(n_c), a].sum()))
    return float(np.mean(costs))


# ---------------------------------------------------------------------------
# Electric vehicle routing with time windows (A2DEPT)
# ---------------------------------------------------------------------------

def evrptw_instances(n_instances, n_customers, n_stations, seed, capacity=100, battery=300.0, speed=1.0, recharge_rate=0.5):
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        coords = rng.random((1 + n_customers + n_stations, 2)) * 100
        demands = np.concatenate([[0], rng.integers(5, 26, size=n_customers), np.zeros(n_stations, dtype=int)])
        ready = np.concatenate([[0.0], rng.uniform(0, 400, size=n_customers), np.zeros(n_stations)])
        due = np.concatenate([[1000.0], ready[1:1 + n_customers] + rng.uniform(100, 300, size=n_customers), np.full(n_stations, 1000.0)])
        service = np.concatenate([[0.0], np.full(n_customers, 10.0), np.zeros(n_stations)])
        out.append({"coords": coords, "demands": demands, "ready": ready, "due": due, "service": service,
                    "n_customers": n_customers, "stations": list(range(1 + n_customers, 1 + n_customers + n_stations)),
                    "capacity": capacity, "battery": battery, "speed": speed, "recharge_rate": recharge_rate, "horizon": 1000.0})
    return out


def evrptw_score(plan, instances):
    """Mean total distance of ``plan(instance) -> list of routes`` (node ids; depot 0 implicit; stations may be revisited). Lower is better."""
    totals = []
    for inst in instances:
        routes = _call(plan, copy.deepcopy(inst))
        require(isinstance(routes, (list, tuple)), "return a list of routes")
        d = distance_matrix(inst["coords"])
        stations = set(inst["stations"])
        visited, total = [], 0.0
        for route in routes:
            route = [int(v) for v in route]
            require(all(0 < v < len(d) for v in route), "route nodes must be customers or stations (depot is implicit)")
            load = sum(inst["demands"][v] for v in route if v not in stations)
            require(load <= inst["capacity"], "vehicle capacity exceeded")
            time, energy, prev = 0.0, inst["battery"], 0
            for v in route:
                dist = d[prev, v]
                energy -= dist
                require(energy >= -1e-9, "battery depleted between nodes")
                time += dist / inst["speed"]
                if v in stations:
                    time += (inst["battery"] - energy) * inst["recharge_rate"]
                    energy = inst["battery"]
                else:
                    require(v not in visited, f"customer {v} served twice")
                    visited.append(v)
                    time = max(time, inst["ready"][v])
                    require(time <= inst["due"][v] + 1e-9, f"time window of customer {v} missed")
                    time += inst["service"][v]
                total += dist
                prev = v
            dist = d[prev, 0]
            require(energy - dist >= -1e-9, "battery depleted returning to the depot")
            require(time + dist / inst["speed"] <= inst["horizon"] + 1e-9, "route exceeds the planning horizon")
            total += dist
        require(set(visited) == set(range(1, inst["n_customers"] + 1)), "every customer must be served exactly once")
        totals.append(total)
    return float(np.mean(totals))


# ---------------------------------------------------------------------------
# Positive-definite finite-sum quadratics (CAE, Section 5.1)
# ---------------------------------------------------------------------------

def quadratic_instances(n_instances, dim, seed, xi=12, n_terms=1000):
    """Aggregate the paper's diagonal finite sum, preserving its objective.

    xi controls the diagonal sampling ranges, not the number of variables.
    Supplying the aggregate to a candidate is a disclosed local simplification
    of the original incremental quasi-Newton algorithm-design experiment.
    """
    rng = rng_for(seed)
    out = []
    for _ in range(n_instances):
        diagonal = np.concatenate((
            rng.uniform(1.0, 10.0 ** (xi / 2), (n_terms, dim // 2)),
            rng.uniform(10.0 ** (-xi / 2), 1.0, (n_terms, dim - dim // 2)),
        ), axis=1).mean(axis=0)
        c = rng.uniform(0.0, 1000.0, (n_terms, dim)).mean(axis=0)
        out.append({"Q": np.diag(diagonal), "c": c, "bounds": None})
    return out


def quadratic_program_score(optimize, instances, max_evals=20000):
    """Mean relative objective gap, computed without subtractive cancellation."""
    values = []
    for inst in instances:
        Q, c = inst["Q"], inst["c"]
        diagonal = np.diag(Q)
        require(np.all(diagonal > 0) and np.array_equal(Q, np.diag(diagonal)),
                "CAE instances require positive diagonal quadratics")
        counter = {"n": 0}

        def objective(x, Q=Q, c=c):
            counter["n"] += 1
            require(counter["n"] <= max_evals, "objective evaluation budget exhausted")
            x = np.asarray(x, dtype=float)
            require(x.shape == c.shape and np.all(np.isfinite(x)), "objective requires a finite vector of the right dimension")
            value = float(0.5 * x @ Q @ x + c @ x)
            require(math.isfinite(value), "objective overflowed")
            return value

        x = np.asarray(_call(optimize, Q.copy(), c.copy(), None, objective), dtype=float)
        require(x.shape == c.shape and np.all(np.isfinite(x)), "return a finite vector of the right dimension")
        optimum = -c / diagonal
        denominator = max(0.5 * float(np.sum(c * c / diagonal)), np.finfo(float).tiny)
        with np.errstate(over="ignore", invalid="ignore"):
            gap = 0.5 * float(np.sum(diagonal * (x - optimum) ** 2)) / denominator
        require(math.isfinite(gap), "candidate produces nonfinite relative objective gap")
        values.append(gap)
    return float(np.mean(values))


def onemax_score(bits, n):
    """Number of ones in a binary string of length n (LMX OneMax). Higher is better."""
    try:
        s = "".join(str(int(b)) for b in (bits if not isinstance(bits, str) else list(bits)))
    except (TypeError, ValueError) as error:
        raise CandidateError(f"expected a binary sequence: {error}") from None
    require(len(s) == n and set(s) <= {"0", "1"}, f"expected a binary string of length {n}")
    return float(s.count("1"))
