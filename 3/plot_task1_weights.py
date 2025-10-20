# plot_task1_weights.py
import json
import matplotlib.pyplot as plt

# Path to the JSONL output from task1.py
file_path = "data/outputs_task1_IS_beta_1.jsonl"

all_weights = []

# Read normalized weights for all prompts
with open(file_path, "r") as f:
    for line in f:
        row = json.loads(line)
        weights = row["continuations"][0]["normalized_weights"]
        all_weights.extend(weights)

# Plot histogram
plt.hist(all_weights, bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], edgecolor="black")
plt.xlabel("Normalized importance weight")
plt.ylabel("Number of samples")
plt.title("SIS weight distribution across all prompts")
plt.savefig('data/task1_histogram_beta_1.jpg')
plt.show()
