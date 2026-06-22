import torch.nn as nn
import torch.nn.functional as F
from config import DROPOUT_RATE

# Create a Model Class that inherits nn.Module
class Model(nn.Module):
    # Input layer (7 features of the vehicle) -->
    # Hidden Layer1 (number of neurons) -->
    # H2 (n) -->
    # output (2 classes of energetical efficiency, 0 = inefficient and 1 = efficient)
    # Dropout(new feature) for decreasing overfitting (autodisabled for testing)
    def __init__(self, in_features=7,h1=16,h2=12,out_features=2):
        super().__init__() # instantiate our nn.Module
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2) 
        self.out = nn.Linear(h2, out_features)
        self.dropout = nn.Dropout(p=DROPOUT_RATE)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.out(x)

        return x
    
