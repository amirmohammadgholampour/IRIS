# ========================
# Import required packages 
# ========================

import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader, TensorDataset 
from torch import optim 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 

# ========================================
# Load and split dataset from scikit learn 
# ========================================

iris_dataset = load_iris() # load dataset 

X = iris_dataset.data
Y = iris_dataset.target 

# split dataset to train and test
x_train, x_test, y_train, y_test = train_test_split(
    X, 
    Y, 
    test_size=0.2, 
    random_state=42, 
    stratify=Y
) 

# ========================================
# Convert type of data to a pytorch tensor 
# ========================================

x_train = torch.tensor(x_train, dtype=torch.float32) 
y_train = torch.tensor(y_train, dtype=torch.long) 

x_test = torch.tensor(x_test, dtype=torch.float32) 
y_test = torch.tensor(y_test, dtype=torch.long) 

# ==========================
# DataLoader and tensor data 
# ==========================

train_ds = TensorDataset(x_train, y_train)
test_ds = TensorDataset(x_test, y_test) 

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True) 
test_loader = DataLoader(test_ds, batch_size=16) 

# ================================
# Sequential neural network config
# ================================

model = nn.Sequential(
    nn.Flatten(), 

    nn.Linear(4, 16), 
    nn.ReLU(), 
    nn.Dropout(0.2), 

    nn.Linear(16, 16), 
    nn.ReLU(), 

    nn.Linear(16, 3)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # use GPU for train or CPU 

# =========================
# Loss and Optimizer config
# =========================
cross_entropy = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001) 

# ================
# Train Operation
# ================

epochs = 30

for epoch in range(epochs): 
    model.train() 
    total_loss = 0 

    for x,y in train_loader: 
        x,y = x.to(device), y.to(device) 

        optimizer.zero_grad()        # remove old gradient
        out = model(x)               # forward pass 
        loss = cross_entropy(out, y) # calculate loss 
        loss.backward()              # backpropagation
        optimizer.step()             # updated weight

        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs} ---- Loss: {total_loss:.4f}\n=======================")

# ===================
# Test and Evaluation
# ===================

model.eval() 
correct = 0 
total = 0 

with torch.no_grad(): 
    for x,y in test_loader: 
        x, y = x.to(device), y.to(device) 
        predicts = model(x).argmax(dim=1)
        correct += (predicts == y).sum().item() 
        total += y.size(0) 
accuracy = correct * 100 / total 

print(f"Test Accuracy: {accuracy:.2f}%")