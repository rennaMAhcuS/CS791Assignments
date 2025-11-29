import json
import random
########################################################################

# Do not modify the lines above

########################################################################

# You can add any import statements from inbuilt libraries here

import math

########################################################################

# Do not install any more external packages. You can only use Python's default libraries such as:
# json, math, itertools, collections, functools, random, heapq, etc.

########################################################################

def normalize(array):
    total = sum(array)
    return [x / total for x in array] if total > 0 else array

generator1=0o5
generator2=0o7

def generate_trellis(generator1, generator2, history_length=3):
    """
    Build trellis for an RSC convolutional code.

    Returns:
        trellis[state][input_bit] = (next_state, [systematic_bit, parity_bit])
    """
    num_states = 1 << (history_length - 1)  # 2^(memory)
    trellis = {}

    for state in range(num_states):
        trellis[state] = {}
        for inp in (0, 1):
            # shift in the new bit
            next_state = ((state << 1) | inp) & (num_states - 1)

            # output systematic bit is input itself
            systematic = inp

            # parity bit computed via XOR according to generator polynomial
            reg = (state << 1) | inp
            parity = 0
            for g in (generator2,):   # use generator2 for parity (RSC)
                bits = reg & g
                parity ^= bin(bits).count("1") % 2

            trellis[state][inp] = (next_state, [systematic, parity])

    return trellis

def viterbi(noisy_output, probability_matrix, trellis):
    """
    Viterbi algorithm to find most likely bit sequence.
    noisy_output: list of observed levels (systematic+parity)
    probability_matrix: probability of observing each level given actual bit
    trellis: from generate_trellis
    """
    T = len(noisy_output) // 2  # because we only use 2 bits (systematic+parity)
    num_states = len(trellis)

    # Initialize DP tables
    dp = [{s: (-float("inf"), []) for s in trellis} for _ in range(T + 1)]
    dp[0][0] = (0.0, [])  # start at state 0

    for t in range(T):
        obs_sys = noisy_output[2*t]
        obs_par = noisy_output[2*t + 1]
        for state in trellis:
            score, path = dp[t][state]
            if score == -float("inf"):
                continue
            for inp, (next_state, out_bits) in trellis[state].items():
                sys_bit, par_bit = out_bits
                p = probability_matrix[sys_bit][obs_sys] * probability_matrix[par_bit][obs_par]
                new_score = score + (0 if p <= 0 else math.log(p))
                if new_score > dp[t+1][next_state][0]:
                    dp[t+1][next_state] = (new_score, path + [inp])

    # pick best final state
    best_state = max(dp[T], key=lambda s: dp[T][s][0])
    return ''.join(str(b) for b in dp[T][best_state][1])

def bcjr(noisy_output, probability_matrix, trellis):
    """
    BCJR algorithm: computes posterior probabilities for each bit.
    Returns: most probable bitstring.
    """
    T = len(noisy_output) // 2
    num_states = len(trellis)

    # forward (alpha) and backward (beta) probabilities
    alpha = [[0.0]*num_states for _ in range(T+1)]
    beta = [[0.0]*num_states for _ in range(T+1)]

    alpha[0][0] = 1.0
    for t in range(T):
        obs_sys = noisy_output[2*t]
        obs_par = noisy_output[2*t + 1]
        for s in range(num_states):
            for inp, (ns, out_bits) in trellis[s].items():
                sys_bit, par_bit = out_bits
                p = probability_matrix[sys_bit][obs_sys] * probability_matrix[par_bit][obs_par]
                alpha[t+1][ns] += alpha[t][s] * p
        # normalize to avoid underflow
        alpha[t+1] = normalize(alpha[t+1])

    beta[T] = [1.0]*num_states
    for t in reversed(range(T)):
        obs_sys = noisy_output[2*t]
        obs_par = noisy_output[2*t + 1]
        for s in range(num_states):
            for inp, (ns, out_bits) in trellis[s].items():
                sys_bit, par_bit = out_bits
                p = probability_matrix[sys_bit][obs_sys] * probability_matrix[par_bit][obs_par]
                beta[t][s] += beta[t+1][ns] * p
        beta[t] = normalize(beta[t])

    # posterior probabilities for each bit
    bits = []
    for t in range(T):
        p0 = p1 = 0.0
        obs_sys = noisy_output[2*t]
        obs_par = noisy_output[2*t + 1]
        for s in range(num_states):
            for inp, (ns, out_bits) in trellis[s].items():
                if inp == 0:
                    sys_bit, par_bit = out_bits
                    p = probability_matrix[sys_bit][obs_sys] * probability_matrix[par_bit][obs_par]
                    p0 += alpha[t][s] * p * beta[t+1][ns]
                else:
                    sys_bit, par_bit = out_bits
                    p = probability_matrix[sys_bit][obs_sys] * probability_matrix[par_bit][obs_par]
                    p1 += alpha[t][s] * p * beta[t+1][ns]
        bits.append('0' if p0 >= p1 else '1')

    return ''.join(bits)
    
class Inference:
    def __init__(self, testcase):
        ### NOTE that you will not have access to the original bitstring in the actual evaluation
        self.noisy_output = testcase["noisy_output"]
        self.length = len(self.noisy_output)//3
        self.probability_matrix = testcase["probability_matrix"]
        self.probability_matrix = [normalize(self.probability_matrix), normalize(self.probability_matrix)[::-1]]
        self.permutation = testcase["permutation"]
        
    def get_viterbi_output(self):
        return ''.join(random.choice('01') for _ in range(self.length))

    def get_bcjr_output(self):
        return ''.join(random.choice('01') for _ in range(self.length))

    def get_turbocode_output(self):
        return ''.join(random.choice('01') for _ in range(self.length))


if __name__ == "__main__":
    with open("turbocodes_testcases.json", "r") as f:
        data = json.load(f)

    testcases = data["testcases"]

    results = []

    for i, testcase in enumerate(testcases, start=1):
        infer = Inference(testcase)

        viterbi_out = infer.get_viterbi_output()
        bcjr_out = infer.get_bcjr_output()
        turbo_out = infer.get_turbocode_output()
        results.append({
            "testcase": i,
            "viterbi_errors": len([j for j in range(len(viterbi_out)) if viterbi_out[j] != testcase["bitstring"][j]]),
            "bcjr_errors": len([j for j in range(len(bcjr_out)) if bcjr_out[j] != testcase["bitstring"][j]]),
            "turbo_errors": len([j for j in range(len(turbo_out)) if turbo_out[j] != testcase["bitstring"][j]]),
        })

    with open("turbocodes_results.json", "w") as f:
        json.dump(results, f, indent=4)
