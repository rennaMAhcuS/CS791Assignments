### Add necessary imports ###
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from models import SimpleNN, CNN

def normalize(q):
    s = torch.sigmoid(q)
    s = s.clamp(min=1e-8, max=1-1e-8)
    return torch.log(s) - torch.log1p(-s)


def train_and_test_NN(datasets, hyperparams, seed=42):
    """
    Train and test a Simple Neural Network model (MLP)
    datasets: tuple of (train_dataset, validation_dataset)
    hyperparams: dictionary containing hyperparameters like learning_rate, epochs, batch_size, etc.

    Returns:
    accuracy: mean validation accuracy
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, validation_dataset = datasets

    # Fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Extract hyperparameters with defaults
    batch_size = hyperparams.get('batch_size', 100)
    learning_rate = hyperparams.get('learning_rate', 0.001)
    weight_decay = hyperparams.get('weight_decay', 1e-4)
    num_epochs = hyperparams.get('num_epochs', 10)
    hidden_size = hyperparams.get('hidden_size', 500)
    dropout_rate = hyperparams.get('dropout_rate', 0.5)

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

    # Model, loss, optimizer
    model = SimpleNN(hidden_size=hidden_size, dropout_rate=dropout_rate).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training Loop
    print("Starting training...\n")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward + optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")

    # Validation Loop
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\nValidation Accuracy: {accuracy:.2f}%\n")

    return accuracy


def train_and_test_CNN(datasets, hyperparams, seed=42):
    """
    Train and test a Convolutional Neural Network model
    datasets: tuple of (train_dataset, validation_dataset)
    hyperparams: dictionary containing hyperparameters like learning_rate, epochs, batch_size, etc.

    Returns:
    accuracy: mean validation accuracy
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, validation_dataset = datasets

    # Fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Extract hyperparameters with defaults
    batch_size = hyperparams.get('batch_size', 100)
    learning_rate = hyperparams.get('learning_rate', 0.001)
    weight_decay = hyperparams.get('weight_decay', 1e-4)
    num_epochs = hyperparams.get('num_epochs', 10)
    dropout_rate = hyperparams.get('dropout_rate', 0.5)

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

    # Model, loss, optimizer
    model = CNN(dropout_rate=dropout_rate).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training Loop
    print("Starting CNN training...\n")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")

    # Validation Loop
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\nValidation Accuracy: {accuracy:.2f}%\n")

    return accuracy
