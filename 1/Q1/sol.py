import json
import itertools
import heapq
from collections import defaultdict

########################################################################

# Do not install any external packages. You can only use Python's default libraries such as:
# json, math, itertools, collections, functools, random, heapq, etc.

########################################################################


class Inference:
    def __init__(self, data):
        """
        Initialize the Inference class with the input data.

        Parameters:
        -----------
        data : dict
            The input data containing the graphical model details, such as variables, cliques, potentials, and k value.
        """
        self.data = data
        self.factors_count = data["Factors_Count"]
        self.states_count = data["State_Count"]
        self.num_observations = data["Number of Observations"]
        self.observation_sequence = data["Observation Sequence"]
        self.transition_potentials = data["Transition Potentials"]
        # convert dict to list of lists in a stable order (by key sorted)
        # input keys are strings "0","1",...; keep that order by sorted int keys
        ordered_keys = sorted(self.transition_potentials.keys(), key=lambda x: int(x))
        self.transition_potentials = [
            self.transition_potentials[k] for k in ordered_keys
        ]
        # Normalize each row of each factor's transition table: input is flattened K^2 with rows grouped in K
        # First compute row sums
        self.transition_potentials_sum = [
            [
                sum(self.transition_potentials[i][j : j + self.states_count])
                for j in range(0, len(self.transition_potentials[i]), self.states_count)
            ]
            for i in range(len(self.transition_potentials))
        ]
        self.transition_potentials = [
            [
                (
                    potential
                    / self.transition_potentials_sum[i][j // self.states_count]
                    if self.transition_potentials_sum[i][j // self.states_count] != 0
                    else 0.0
                )
                for j, potential in enumerate(self.transition_potentials[i])
            ]
            for i in range(len(self.transition_potentials))
        ]

        # State-factor potentials: array length K^(M+1), where last digit is observed variable.
        self.state_factor_potentials = data["State_Factor_Potentials"]
        # Normalize in blocks of size K as the template indicated: group consecutive K entries and normalize each block
        s = self.states_count
        blocks = [
            sum(self.state_factor_potentials[i : i + s])
            for i in range(0, len(self.state_factor_potentials), s)
        ]
        normalized = []
        for idx, val in enumerate(self.state_factor_potentials):
            block_idx = idx // s
            denom = blocks[block_idx] if blocks[block_idx] != 0 else 1.0
            normalized.append(val / denom)
        self.state_factor_potentials = normalized

        # default top-k (may be overridden by fields in input)
        self.k = data.get("K", data.get("TopK", data.get("k", 3)))

        # placeholders for triangulation/junction tree (filled if user asks)
        self.cliques = None
        self.junction_tree = None
        self.clique_potentials = None
        self._Z = None

    def triangulate_and_get_cliques(self):
        """
        Triangulate the undirected graph and extract the maximal cliques.

        Simple constructive triangulation for FHMM:
        - We treat variables as S_{f,t} (f in 0..M-1, t in 0..T-1).
        - Create a clique for each time t containing all factors at that time (the state-factor clique).
        - Create a clique for each factor f and t>0 containing the pair (S_{f,t-1}, S_{f,t}) (the transition clique).
        These cliques are sufficient for later (simple) junction tree construction for the FHMM structure.
        """
        M = self.factors_count
        T = self.num_observations
        cliques = []

        # Helper: index of variable (time-major): var_idx = t*M + f
        for t in range(T):
            clique = [t * M + f for f in range(M)]
            cliques.append(clique)

        for t in range(1, T):
            for f in range(M):
                clique = [(t - 1) * M + f, t * M + f]
                cliques.append(clique)

        # Remove duplicates (preserve order)
        seen = set()
        uniq = []
        for c in cliques:
            key = tuple(sorted(c))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        self.cliques = uniq
        return self.cliques

    def get_junction_tree(self):
        """
        Construct a simple junction tree from the maximal cliques.
        We'll connect time-cliques sequentially (t to t+1) using their intersections (which are the factor nodes).
        This is a simple, valid junction tree for the FHMM clique structure built above.
        Returns a dict adjacency list: node index -> list of (neighbor_index, separator_set)
        """
        if self.cliques is None:
            self.triangulate_and_get_cliques()

        # Build adjacency by connecting time joint cliques in time order (they are at start of self.cliques)
        M = self.factors_count
        T = self.num_observations

        # Find indices of the "time joint" cliques (size M, one per t) in self.cliques order
        time_clique_indices = []
        for idx, c in enumerate(self.cliques):
            if len(c) == M and all((i // M) == (c[0] // M) for i in c):
                # heuristic: ensure it's a time clique
                time_clique_indices.append(idx)

        # Fallback: first T cliques assumed to be time cliques (our triangulate created them first)
        if len(time_clique_indices) < T:
            time_clique_indices = list(range(min(T, len(self.cliques))))

        adj = {i: [] for i in range(len(self.cliques))}
        # connect sequential time cliques
        for a, b in zip(time_clique_indices, time_clique_indices[1:]):
            sep = list(set(self.cliques[a]) & set(self.cliques[b]))
            adj[a].append((b, sep))
            adj[b].append((a, sep))

        self.junction_tree = adj
        return self.junction_tree

    def assign_potentials_to_cliques(self):
        """
        Assign potentials to the cliques in the junction tree.

        Mapping:
        - For each time clique (variables S_{*,t}), we assign the emission potentials for that time.
          We store the function computing emission potential for a joint factor assignment at that time.
        - For each transition clique (pair of variables for factor f at times t-1,t), we assign the transition table.
        The stored potentials are callable or lookup tables used by message passing / brute-force enumeration later.
        """
        if self.cliques is None:
            self.triangulate_and_get_cliques()
        if self.junction_tree is None:
            self.get_junction_tree()

        M = self.factors_count
        T = self.num_observations
        K = self.states_count

        clique_potentials = {}

        # For time cliques (size M): store emission as a function mapping tuple(factor_states), obs -> emission prob
        # but to keep simple store the raw normalized array self.state_factor_potentials and a helper to index it.
        def emission_prob(factor_states, obs):
            # factor_states: iterable of length M with values in 0..K-1
            idx = 0
            for s in factor_states:
                idx = idx * K + int(s)
            idx = idx * K + int(obs)
            return self.state_factor_potentials[idx]

        # Transition potentials stored per factor index (list of K^2 flattened row-major prev*K + next)
        # Assign them to cliques that match size 2
        for idx, c in enumerate(self.cliques):
            if len(c) == M:
                # time clique: no single time attached; we store emission helper
                clique_potentials[idx] = ("emission", emission_prob)
            elif len(c) == 2:
                # transition clique: determine which factor it is by checking positions mod M
                a, b = c
                # factor index is a % M if they are pair (t-1,t)
                factor_idx = a % M
                clique_potentials[idx] = (
                    "transition",
                    factor_idx,
                    self.transition_potentials[factor_idx],
                )
            else:
                # fallback: empty potential
                clique_potentials[idx] = ("none",)

        self.clique_potentials = clique_potentials
        return self.clique_potentials

    def get_z_value(self):
        """
        Compute the partition function (Z value) of the graphical model
        using a forward message passing algorithm (sum-product).
        """
        M, T, K = self.factors_count, self.num_observations, self.states_count
        obs_seq = self.observation_sequence
        transitions = self.transition_potentials
        emissions = self.state_factor_potentials

        # enumerate all joint states of M factors
        joint_states = list(itertools.product(range(K), repeat=M))
        num_joint = len(joint_states)

        # emission probability lookup: emission_prob[x][obs]
        emission_prob = [
            [
                emissions[
                    sum(s * (K ** (M - 1 - i)) for i, s in enumerate(state)) * K + obs
                ]
                for obs in range(K)
            ]
            for state in joint_states
        ]

        # transition matrix between joint states
        transition_prob = [[1.0] * num_joint for _ in range(num_joint)]
        for i, prev in enumerate(joint_states):
            for j, nxt in enumerate(joint_states):
                p = 1.0
                for f in range(M):
                    p *= transitions[f][prev[f] * K + nxt[f]]
                transition_prob[i][j] = p

        # forward messages
        alpha = [emission_prob[i][obs_seq[0]] for i in range(num_joint)]
        for t in range(1, T):
            new_alpha = []
            for j in range(num_joint):
                s = 0.0
                for i in range(num_joint):
                    s += alpha[i] * transition_prob[i][j]
                new_alpha.append(s * emission_prob[j][obs_seq[t]])
            alpha = new_alpha

        Z = sum(alpha)
        self._Z = Z
        return Z

    def compute_marginals(self):
        """
        Compute marginals for each hidden variable using forward–backward
        (message passing on the super-HMM).
        Returns: list of length M*T, each entry length K (prob dist).
        """
        M, T, K = self.factors_count, self.num_observations, self.states_count
        obs_seq = self.observation_sequence
        transitions = self.transition_potentials
        emissions = self.state_factor_potentials

        joint_states = list(itertools.product(range(K), repeat=M))
        num_joint = len(joint_states)

        # emission_prob[x][obs]
        emission_prob = [
            [
                emissions[
                    sum(s * (K ** (M - 1 - i)) for i, s in enumerate(state)) * K + obs
                ]
                for obs in range(K)
            ]
            for state in joint_states
        ]

        # transition_prob[i][j]
        transition_prob = [[1.0] * num_joint for _ in range(num_joint)]
        for i, prev in enumerate(joint_states):
            for j, nxt in enumerate(joint_states):
                p = 1.0
                for f in range(M):
                    p *= transitions[f][prev[f] * K + nxt[f]]
                transition_prob[i][j] = p

        # forward
        alpha = [[0.0] * num_joint for _ in range(T)]
        for i in range(num_joint):
            alpha[0][i] = emission_prob[i][obs_seq[0]]
        for t in range(1, T):
            for j in range(num_joint):
                s = 0.0
                for i in range(num_joint):
                    s += alpha[t - 1][i] * transition_prob[i][j]
                alpha[t][j] = s * emission_prob[j][obs_seq[t]]

        # backward
        beta = [[0.0] * num_joint for _ in range(T)]
        for i in range(num_joint):
            beta[T - 1][i] = 1.0
        for t in reversed(range(T - 1)):
            for i in range(num_joint):
                s = 0.0
                for j in range(num_joint):
                    s += (
                        transition_prob[i][j]
                        * emission_prob[j][obs_seq[t + 1]]
                        * beta[t + 1][j]
                    )
                beta[t][i] = s

        Z = sum(alpha[T - 1])
        self._Z = Z

        # marginals for each factor variable
        N = M * T
        marginals = [[0.0] * K for _ in range(N)]
        for t in range(T):
            for x_idx, state in enumerate(joint_states):
                weight = alpha[t][x_idx] * beta[t][x_idx] / Z
                for f in range(M):
                    marginals[t * M + f][state[f]] += weight
        return marginals

    def compute_top_k(self):
        """
        Compute top-k assignments using max-product style DP (k-best Viterbi).
        """
        M, T, K = self.factors_count, self.num_observations, self.states_count
        k = int(self.k) if self.k is not None else 3
        obs_seq = self.observation_sequence
        transitions = self.transition_potentials
        emissions = self.state_factor_potentials

        joint_states = list(itertools.product(range(K), repeat=M))
        num_joint = len(joint_states)

        # emission_prob[x][obs]
        emission_prob = [
            [
                emissions[
                    sum(s * (K ** (M - 1 - i)) for i, s in enumerate(state)) * K + obs
                ]
                for obs in range(K)
            ]
            for state in joint_states
        ]

        # transition_prob[i][j]
        transition_prob = [[1.0] * num_joint for _ in range(num_joint)]
        for i, prev in enumerate(joint_states):
            for j, nxt in enumerate(joint_states):
                p = 1.0
                for f in range(M):
                    p *= transitions[f][prev[f] * K + nxt[f]]
                transition_prob[i][j] = p

        # DP: at each t, for each state j, keep top-k (prob, path)
        dp = [[[] for _ in range(num_joint)] for _ in range(T)]
        for j in range(num_joint):
            prob = emission_prob[j][obs_seq[0]]
            dp[0][j] = [(prob, [j])]

        for t in range(1, T):
            for j in range(num_joint):
                candidates = []
                for i in range(num_joint):
                    for prob, path in dp[t - 1][i]:
                        new_prob = (
                            prob * transition_prob[i][j] * emission_prob[j][obs_seq[t]]
                        )
                        candidates.append((new_prob, path + [j]))
                # keep top k
                dp[t][j] = heapq.nlargest(k, candidates, key=lambda x: x[0])

        # collect all candidates at final time
        all_cands = []
        for j in range(num_joint):
            all_cands.extend(dp[T - 1][j])
        best = heapq.nlargest(k, all_cands, key=lambda x: x[0])

        # ensure Z available for normalization
        Z = self._Z if self._Z is not None else self.get_z_value()

        result = []
        for prob, path in best:
            # expand joint states to individual factor states
            assignment = []
            for state_idx in path:
                assignment.extend(joint_states[state_idx])
            result.append({"assignment": assignment, "probability": prob / Z})
        return result


########################################################################

# Do not change anything below this line

########################################################################


class Get_Input_and_Check_Output:
    def __init__(self, file_name):
        with open(file_name, "r") as file:
            self.data = json.load(file)

    def get_output(self):
        n = len(self.data)
        output = []
        for i in range(n):
            inference = Inference(self.data[i]["Input"])
            z_value = inference.get_z_value()
            marginals = inference.compute_marginals()
            top_k_assignments = inference.compute_top_k()
            output.append(
                {
                    "Marginals": marginals,
                    "Top_k_assignments": top_k_assignments,
                    "Z_value": z_value,
                }
            )
        self.output = output

    def write_output(self, file_name):
        with open(file_name, "w") as file:
            json.dump(self.output, file, indent=4)


if __name__ == "__main__":
    evaluator = Get_Input_and_Check_Output("TestCases.json")
    evaluator.get_output()
    evaluator.write_output("Sample_Testcase_Output.json")
