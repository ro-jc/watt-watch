import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- 1. The Model Architecture ---
class MeterDigitCNN(nn.Module):
    def __init__(self, num_classes=11): # 0-9 plus Blank
        super(MeterDigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        # 28x28 -> pool -> 14x14 -> pool -> 7x7
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train():
    # --- 2. Data Loading & Augmentation ---
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1), # Ensure 1-channel input
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)), # Simulate YOLO crop jitter
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # PyTorch automatically uses the folder names (0, 1, 2...) as the class labels
    dataset = datasets.ImageFolder('./cnn_dataset/train', transform=transform)
    
    # Save the class mapping so we know which folder corresponds to which output node later
    class_names = dataset.classes
    print(f"Classes found: {class_names}")
    
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # --- 3. Training Setup ---
    model = MeterDigitCNN(num_classes=len(class_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 40
    print("Starting training...")
    
    # --- 4. The Training Loop ---
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in dataloader:
            optimizer.zero_grad()
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(dataloader):.4f} | Accuracy: {accuracy:.2f}%")

    # --- 5. Save the Weights ---
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': class_names
    }, 'meter_cnn.pth')
    
    print("✅ Model trained and saved as 'meter_cnn.pth'")

if __name__ == '__main__':
    train()
