### Add necessary imports ###
import argparse
import random

import torch
from matplotlib import pyplot as plt
from torchvision import datasets, transforms

from acquisition_functions import expected_improvement, probability_of_improvement
from kernels import rbf_kernel, matern_kernel, rational_quadratic_kernel
from train_test import train_and_test_NN
from utils import gaussian_process_predict, optimize_hyperparameters, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description='Train and Test Models with Hyperparameters')
    # Add arguments as per requirements
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--model_type', type=str, choices=['nn', 'cnn'], default='nn', help='Type of model to use')
    parser.add_argument('--acquisition_function', type=str, choices=['ei', 'pi'], default='ei',
                        help='Acquisition function to use')
    parser.add_argument('--kernel', type=str, choices=['rbf', 'matern', 'rational_quadratic'], default='rbf',
                        help='Kernel function to use')
    parser.add_argument('--max_budget', type=int, default=25, help='Maximum budget for hyperparameter optimization')
    parser.add_argument('--init_points', type=int, default=10,
                        help='Number of initial random points for hyperparameter optimization')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)

    assert args.max_budget >= args.init_points, "max_budget should be greater than init_points"

    if args.kernel == 'rbf':
        kernel_func = rbf_kernel
    elif args.kernel == 'matern':
        kernel_func = matern_kernel
    elif args.kernel == 'rational_quadratic':
        kernel_func = rational_quadratic_kernel

    if args.acquisition_function == 'ei':
        acquisition_func = expected_improvement
    elif args.acquisition_function == 'pi':
        acquisition_func = probability_of_improvement

    transform = transforms.Compose([transforms.ToTensor(), ])

    train_validation_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_size = int(0.8 * len(train_validation_dataset))
    validation_size = len(train_validation_dataset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(train_validation_dataset,
                                                                      [train_size, validation_size])
    train_val_datasets = (train_dataset,
                          validation_dataset)  # Give this as input to train_and_test_NN or train_and_test_CNN functions

    # Perform 'init_points' initial random hyperparameter sampling from the hyperparameter space
    if args.model_type == 'nn':
        print("\n=== Training SimpleNN ===")

        # Define hyperparameter search space
        hidden_size_options = [100, 200, 300, 400, 500]
        batch_size_options = [16, 32, 64, 128, 256]
        dropout_rate_range = (0.0, 0.5)


        def sample_random_hyperparams():
            return {'batch_size': random.choice(batch_size_options),
                    'learning_rate': 10 ** random.uniform(-5, -1),  # log scale between 1e-5 and 1e-1
                    'weight_decay': 10 ** random.uniform(-6, -2),  # log scale between 1e-6 and 1e-2
                    'num_epochs': 5,
                    'hidden_size': random.choice(hidden_size_options),
                    'dropout_rate': random.uniform(*dropout_rate_range)}


        X_train = []
        y_train = []

        # Warm-up initial random points
        for i in range(args.init_points):
            hyperparams = sample_random_hyperparams()
            accuracy = train_and_test_NN(train_val_datasets, hyperparams)
            X_train.append([hyperparams['batch_size'], hyperparams['learning_rate'], hyperparams['weight_decay'],
                            hyperparams['num_epochs'], hyperparams['hidden_size'], hyperparams['dropout_rate']])
            y_train.append(accuracy)
            print(f"Init point {i + 1}/{args.init_points}, Validation Accuracy: {accuracy:.2f}%")

        # Bayesian Optimization loop
        for step in range(args.max_budget - args.init_points):
            # Optimize kernel hyperparameters
            kernel_params = optimize_hyperparameters(X_train, y_train, kernel_func)


            # Predict mean and variance for candidate points
            def generate_candidates(num_candidates=100):
                candidates = []
                for _ in range(num_candidates):
                    candidate = sample_random_hyperparams()
                    candidates.append([candidate['batch_size'], candidate['learning_rate'], candidate['weight_decay'],
                                       candidate['num_epochs'], candidate['hidden_size'], candidate['dropout_rate']])
                return candidates


            candidates = generate_candidates()
            # Unpack kernel parameters
            length_scale, sigma_f = kernel_params
            # Run GP prediction correctly
            mu, sigma = gaussian_process_predict(X_train, y_train, candidates, kernel_func, length_scale, sigma_f)

            # Compute acquisition values
            acquisition_values = acquisition_func(mu, sigma, max(y_train))

            # Select candidate with highest acquisition value
            best_index = acquisition_values.argmax()
            best_candidate_params = candidates[best_index]

            # Convert candidate params back to dict form
            hyperparams = {'batch_size': int(best_candidate_params[0]), 'learning_rate': best_candidate_params[1],
                           'weight_decay': best_candidate_params[2], 'num_epochs': int(best_candidate_params[3]),
                           'hidden_size': int(best_candidate_params[4]), 'dropout_rate': best_candidate_params[5]}

            # Evaluate selected hyperparameters
            accuracy = train_and_test_NN(train_val_datasets, hyperparams)

            # Update training data
            X_train.append(best_candidate_params)
            y_train.append(accuracy)

            print(f"Step {step + 1}/{args.max_budget - args.init_points}, Validation Accuracy: {accuracy:.2f}%")

        # Plot validation accuracy progression
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(y_train) + 1), y_train, marker='o')
        plt.title('Validation Accuracy over Bayesian Optimization Steps')
        plt.xlabel('Iteration')
        plt.ylabel('Validation Accuracy (%)')
        plt.grid(True)
        plt.savefig(f'{args.acquisition_function}_{args.kernel}_{args.max_budget}.png')
        plt.show()
