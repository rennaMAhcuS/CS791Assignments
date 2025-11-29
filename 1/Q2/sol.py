import json
import heapq
import itertools

########################################################################

# Do not install any external packages. You can only use Python's default libraries such as:
# json, math, itertools, collections, functools, random, heapq, etc.

########################################################################


def _normalize(vec):
    s = sum(vec)
    if s <= 0.0:
        n = len(vec)
        return [1.0 / n] * n
    inv = 1.0 / s
    return [x * inv for x in vec]


class Inference:
    def __init__(self, data):
        self.factors_count = data["Factors_Count"]
        self.states_count = data["State_Count"]
        self.num_observations = data["Number of Observations"]
        self.observation_sequence = data["Observation Sequence"]
        self.transition_potentials = data["Transition Potentials"]
        self.transition_potentials = list(self.transition_potentials.values())
        self.transition_potentials_sum = [
            [
                sum(self.transition_potentials[i][j : j + self.states_count])
                for j in range(0, len(self.transition_potentials[i]), self.states_count)
            ]
            for i in range(len(self.transition_potentials))
        ]
        self.transition_potentials = [
            [
                potential / self.transition_potentials_sum[i][j // self.states_count]
                for j, potential in enumerate(self.transition_potentials[i])
            ]
            for i in range(len(self.transition_potentials))
        ]

        self.state_factor_potentials = data["State_Factor_Potentials"]
        self.state_factor_potentials_sum = [
            sum(self.state_factor_potentials[i : i + self.states_count])
            for i in range(0, len(self.state_factor_potentials), self.states_count)
        ]
        self.state_factor_potentials = [
            potential / self.state_factor_potentials_sum[i // self.states_count]
            for i, potential in enumerate(self.state_factor_potentials)
        ]

        self._precompute_emissions()

        self.variables_count = self.factors_count * self.num_observations

        K = self.states_count
        F = self.factors_count
        T = self.num_observations
        # Messages: initialize to uniform positive values
        self.messages_from_factors_to_variables = [
            [[1.0 / K] * K for _ in range(F)] for _ in range(T)
        ]  # emission factor -> var (t,f)
        # transitions: for each edge (t-1,t), for each factor f, 2 directions (to left var index 0, to right var index 1)
        self.messages_from_transitions_to_variables = [  # length T-1
            [[[1.0 / K] * K for _ in range(2)] for _ in range(F)] for _ in range(T - 1)
        ]
        self.messages_from_variables_to_factors = [
            [[1.0 / K] * K for _ in range(F)] for _ in range(T)
        ]  # var -> emission factor
        self.messages_from_variables_to_transitions = [
            [[[1.0 / K] * K for _ in range(2)] for _ in range(F)] for _ in range(T - 1)
        ]

    def _precompute_emissions(self):
        """Builds, for each t, a table phi_t of length K^F where index is base-K encoding of hidden vector (factor_0 as most significant)."""
        K = self.states_count
        F = self.factors_count
        T = self.num_observations
        # The provided state_factor_potentials is arranged such that index = a1 a2 ... aF a_obs in base K.
        # Therefore, for a given hidden index H (over F digits) and observation o, the potential is at H*K + o.
        total_hidden_configs = K**F
        self.emission_tables = []
        for t in range(T):
            o = self.observation_sequence[t]
            table = [0.0] * total_hidden_configs
            base = 0
            # For each hidden joint index h, pick potential at h*K + o
            for h in range(total_hidden_configs):
                table[h] = self.state_factor_potentials[h * K + o]
            self.emission_tables.append(table)

    def _joint_index(self, states_tuple):
        """Convert a tuple of length F with base-K digits (factor_0 is most significant) to an integer index in [0,K^F)."""
        idx = 0
        K = self.states_count
        for s in states_tuple:
            idx = idx * K + s
        return idx

    def _iterate_over_joint_except(self, F, K, fixed_index, fixed_value):
        """Yield (other_states_tuple, joint_index_with_fixed) by iterating all assignments of the other F-1 variables given one fixed var value."""
        # Build ranges for each position
        ranges = [range(K) for _ in range(F)]
        ranges[fixed_index] = [fixed_value]
        for states in itertools.product(*ranges):
            yield states, self._joint_index(states)

    def compute_marginals(self, max_iters=2000, tol=1e-12, damping=0.01):
        # Run LBP iterations and then form beliefs per variable
        self.factor_in_fhmm(max_iters=max_iters, tol=tol, damping=damping)
        K = self.states_count
        F = self.factors_count
        T = self.num_observations
        beliefs = []
        for t in range(T):
            for f in range(F):
                
                prod = [1.0] * K
                
                m_emission = self.messages_from_factors_to_variables[t][f]
                for k in range(K):
                    prod[k] *= m_emission[k]
                if t > 0:
                    m_trans_left = self.messages_from_transitions_to_variables[t - 1][f][1]
                    for k in range(K):
                        prod[k] *= m_trans_left[k]
                if t < T - 1:
                    m_trans_right = self.messages_from_transitions_to_variables[t][f][0]
                    for k in range(K):
                        prod[k] *= m_trans_right[k]
                beliefs.append(_normalize(prod))
        self.variable_beliefs = beliefs
        return beliefs

    def loopy_belief_propagate_to_variable(
        self,
        prev_beliefs,
        prev_messages,
        prev_messages_from_variables,
        clique_members,
        composition_func,
        marginalization_func,
        inverse_composition_func,
    ):
        """
        Helper for factor -> variable update using sum-product.
        Here we implement the emission factor at a fixed time t sending messages to each variable (chain) at that time.
        - prev_messages_from_variables: list of length F with arrays K of variable->factor messages for time t
        - prev_messages: not used here (kept for signature compatibility)
        - clique_members: tuple (t_index)
        Returns: list of F message arrays (each length K) from emission factor to each variable.
        """
        
        t = clique_members[0]
        F = self.factors_count
        K = self.states_count
        phi_t = self.emission_tables[t]
        out = [[0.0] * K for _ in range(F)]

        for f in range(F):
            for k in range(K):
                s = 0.0
                for states, hidx in self._iterate_over_joint_except(F, K, f, k):
                    prod_other = 1.0
                    for j in range(F):
                        if j == f:
                            continue
                        prod_other *= prev_messages_from_variables[j][states[j]]
                    s += phi_t[hidx] * prod_other
                out[f][k] = s
            
            out[f] = _normalize(out[f])
        return out

    def loopy_belief_propagate_to_factor(
        self,
        prev_beliefs,
        factor_beliefs,
        prev_messages,
        prev_messages_from_factor,
        size_of_clique,
        composition_func,
        inverse_composition_func,
    ):
        """
        Generic helper for variable -> factor update (product of incoming messages from all other neighbors of the variable).
        In our FHMM, each variable (t,f) neighbors: emission factor at time t, and up to two transition factors ((t-1,t) and (t,t+1)).
        - prev_messages_from_factor: dict-like with keys 'emission','left','right' giving incoming messages from those factors to the variable.
        Returns: dict with messages from variable to ('emission','left','right'), each length-K.
        """
        K = self.states_count
        m_in_emission = prev_messages_from_factor.get("emission", [1.0] * K)
        m_in_left = prev_messages_from_factor.get("left", [1.0] * K)
        m_in_right = prev_messages_from_factor.get("right", [1.0] * K)
        prod_all = [m_in_emission[k] * m_in_left[k] * m_in_right[k] for k in range(K)]

        to_emission = _normalize(
            [
                prod_all[k] / (m_in_emission[k] if m_in_emission[k] > 0 else 1.0)
                for k in range(K)
            ]
        )
        to_left = _normalize(
            [
                prod_all[k] / (m_in_left[k] if m_in_left[k] > 0 else 1.0)
                for k in range(K)
            ]
        )
        to_right = _normalize(
            [
                prod_all[k] / (m_in_right[k] if m_in_right[k] > 0 else 1.0)
                for k in range(K)
            ]
        )
        return {"emission": to_emission, "left": to_left, "right": to_right}

    def factor_in_fhmm(self, max_iters=20, tol=1e-6, damping=0.0):
        """
        Run loopy belief propagation for the FHMM.
        We use a synchronous (flooding) schedule per iteration:
        1) variable -> transition (both sides) and variable -> emission
        2) transition -> variable (both sides)
        3) emission -> variable
        Damping: new = (1-d)*new + d*old  (if damping>0).
        Convergence is checked on variable beliefs constructed from incoming messages.
        """
        K = self.states_count
        F = self.factors_count
        T = self.num_observations

        def damp(old, new):
            if damping <= 0.0:
                return new
            return [damping * o + (1.0 - damping) * n for o, n in zip(old, new)]

        # Helper to compute variable beliefs for convergence monitoring
        def current_beliefs():
            blfs = []
            for t in range(T):
                for f in range(F):
                    prod = [1.0] * K
                    # emission
                    m_emission = self.messages_from_factors_to_variables[t][f]
                    for k in range(K):
                        prod[k] *= m_emission[k]
                    # left trans
                    if t > 0:
                        m_trans_left = self.messages_from_transitions_to_variables[t - 1][f][1]
                        for k in range(K):
                            prod[k] *= m_trans_left[k]
                    # right trans
                    if t < T - 1:
                        m_trans_right = self.messages_from_transitions_to_variables[t][f][0]
                        for k in range(K):
                            prod[k] *= m_trans_right[k]
                    blfs.append(_normalize(prod))
            return blfs

        prev_beliefs = current_beliefs()

        for _it in range(max_iters):
            # 1) Variable -> Transition and Emission messages
            new_v2t = [[[None, None] for _ in range(F)] for _ in range(T - 1)]
            new_v2f = [[None for _ in range(F)] for _ in range(T)]

            for t in range(T):
                for f in range(F):
                    # incoming factor->var messages for (t,f)
                    m_emission = self.messages_from_factors_to_variables[t][f]
                    m_left = (
                        self.messages_from_transitions_to_variables[t - 1][f][1]
                        if t > 0
                        else [1.0] * K
                    )
                    m_right = (
                        self.messages_from_transitions_to_variables[t][f][0]
                        if t < T - 1
                        else [1.0] * K
                    )
                    res = self.loopy_belief_propagate_to_factor(
                        prev_beliefs=None,
                        factor_beliefs=None,
                        prev_messages=None,
                        prev_messages_from_factor={
                            "emission": m_emission,
                            "left": m_left,
                            "right": m_right,
                        },
                        size_of_clique=None,
                        composition_func=None,
                        inverse_composition_func=None,
                    )
                    # to emission
                    new_v2f[t][f] = res["emission"]
                    # to transitions
                    if t > 0:
                        new_v2t[t - 1][f][0] = res["left"]  
                    if t < T - 1:
                        new_v2t[t][f][1] = res["right"]  

            # Write back with damping + normalize
            for e in range(T - 1):
                for f in range(F):
                    # index 0 in new_v2t[e][f] corresponds to message from right variable (t=e+1) to the transition (towards left var)
                    if new_v2t[e][f][0] is not None:
                        old = self.messages_from_variables_to_transitions[e][f][1]  
                        self.messages_from_variables_to_transitions[e][f][1] = (
                            _normalize(damp(old, new_v2t[e][f][0]))
                        )
                    if new_v2t[e][f][1] is not None:
                        old = self.messages_from_variables_to_transitions[e][f][0] 
                        self.messages_from_variables_to_transitions[e][f][0] = (
                            _normalize(damp(old, new_v2t[e][f][1]))
                        )

            for t in range(T):
                for f in range(F):
                    old = self.messages_from_variables_to_factors[t][f]
                    self.messages_from_variables_to_factors[t][f] = _normalize(
                        damp(old, new_v2f[t][f])
                    )

            # 2) Transition -> Variable messages (sum over neighbor with transition matrix)
            for e in range(T - 1):
                for f in range(F):
                    trans = self.transition_potentials[f]
                    m_from_left = self.messages_from_variables_to_transitions[e][f][0]  # from left var (t) to transition
                    msg_to_right = [0.0] * K
                    for x_next in range(K):
                        s = 0.0
                        col_index = x_next
                        for x_prev in range(K):
                            prob = trans[x_prev * K + col_index]
                            s += prob * m_from_left[x_prev]
                        msg_to_right[x_next] = s
                    # message to left variable x_{t,f}
                    m_from_right = self.messages_from_variables_to_transitions[e][f][1]  # from right var (t+1) to transition
                    msg_to_left = [0.0] * K
                    for x_prev in range(K):
                        s = 0.0
                        row_index = x_prev
                        for x_next in range(K):
                            prob = trans[row_index * K + x_next]
                            s += prob * m_from_right[x_next]
                        msg_to_left[x_prev] = s
                    old_right = self.messages_from_transitions_to_variables[e][f][1]  # to right variable (index 1)
                    old_left = self.messages_from_transitions_to_variables[e][f][0]  # to left variable (index 0)
                    self.messages_from_transitions_to_variables[e][f][1] = _normalize(
                        damp(old_right, msg_to_right)
                    )
                    self.messages_from_transitions_to_variables[e][f][0] = _normalize(
                        damp(old_left, msg_to_left)
                    )

            # 3) Emission -> Variable messages
            for t in range(T):
                prev_m_v2f = self.messages_from_variables_to_factors[t]
                new_msgs = self.loopy_belief_propagate_to_variable(
                    prev_beliefs=None,
                    prev_messages=None,
                    prev_messages_from_variables=prev_m_v2f,
                    clique_members=(t,),
                    composition_func=None,
                    marginalization_func=None,
                    inverse_composition_func=None,
                )
                for f in range(F):
                    old = self.messages_from_factors_to_variables[t][f]
                    self.messages_from_factors_to_variables[t][f] = _normalize(
                        damp(old, new_msgs[f])
                    )

            # Check convergence on beliefs
            blfs = current_beliefs()
            max_diff = 0.0
            for b_old, b_new in zip(prev_beliefs, blfs):
                for k in range(K):
                    d = abs(b_old[k] - b_new[k])
                    if d > max_diff:
                        max_diff = d
            prev_beliefs = blfs
            if max_diff < tol:
                break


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
            marginals = inference.compute_marginals()
            output.append(
                {
                    "Marginals": marginals,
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
