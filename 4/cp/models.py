### Add necessary imports ###
from torch import nn

class SimpleNN(nn.Module):
    def __init__(self, input_size=784, hidden_size=500, num_classes=10, dropout_rate=0.5):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten the input
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


### Complete the CNN class here ###
class CNN(nn.Module):
    def __init__(self, base_channels=32, kernel_size=3, dropout_rate=0.3, num_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, base_channels, kernel_size, padding=1)
        self.conv2 = nn.Conv2d(base_channels, base_channels * 2, kernel_size, padding=1)
        self.conv3 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

        # Replace hardcoded flatten size with global avg pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = self.gap(x)                         # (batch, C, 1, 1)
        x = x.view(x.size(0), -1)               # flatten → (batch, C)
        x = self.dropout(x)
        x = self.fc(x)
        return x

