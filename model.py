# model.py
import torch
import torch.nn as nn

class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        # Layer 1
        self.l1 = nn.Linear(input_size, hidden_size) 
        # Layer 2
        self.l2 = nn.Linear(hidden_size, hidden_size) 
        # Layer 3 (Output Layer)
        self.l3 = nn.Linear(hidden_size, num_classes)
        # Activation function (ReLU)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.relu(out)
        out = self.l3(out)
        # Loss function aage ja kar CrossEntropyLoss use hogi, 
        # jo automatically Softmax apply kar deti hai.
        return out