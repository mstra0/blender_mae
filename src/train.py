import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import numpy as np

# --- Configuration ---
DATASET_DIR = "./dataset"
MODEL_OUTPUT_PATH = "./pose_predictor.pth"
BONE_ORDER_PATH = "./bone_order.json"

# Hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32 # Will be 1 for our dummy dataset, but good to have
EPOCHS = 50
NUM_WORKERS = 0 # For DataLoader

# MLP Architecture
INPUT_SIZE = 18 * 3  # 18 keypoints * 3 values (x, y, z)
HIDDEN_SIZE_1 = 1024
HIDDEN_SIZE_2 = 1024
HIDDEN_SIZE_3 = 512
# Output size will be determined by the number of bones in the dataset

# --- 1. Dataset Loading ---

class PoseDataset(Dataset):
    """Custom dataset for loading 2.5D keypoints and 3D rotations."""

    def __init__(self, dataset_dir, bone_order_path):
        self.sample_dirs = sorted([os.path.join(dataset_dir, d) for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
        if not self.sample_dirs:
            raise FileNotFoundError(f"No data samples found in directory: {dataset_dir}")
        self.bone_order = self._determine_bone_order(bone_order_path)

    def _determine_bone_order(self, bone_order_path):
        """
        Determines the bone order from the first sample and saves it.
        This ensures the model output is consistent.
        """
        first_target_path = os.path.join(self.sample_dirs[0], "target_rotations_3d.json")
        with open(first_target_path, 'r') as f:
            data = json.load(f)

        bone_order = sorted(data["bones"].keys())

        # Save the bone order for the inference script to use
        with open(bone_order_path, 'w') as f:
            json.dump(bone_order, f)

        print(f"Determined bone order ({len(bone_order)} bones) and saved to {bone_order_path}")
        return bone_order

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, idx):
        sample_dir = self.sample_dirs[idx]

        # Load source keypoints
        source_path = os.path.join(sample_dir, "source_keypoints_2.5d.json")
        with open(source_path, 'r') as f:
            source_data = json.load(f)

        # Flatten keypoints [18, 3] -> [54]
        keypoints = np.array(source_data["keypoints"], dtype=np.float32).flatten()

        # Load target rotations
        target_path = os.path.join(sample_dir, "target_rotations_3d.json")
        with open(target_path, 'r') as f:
            target_data = json.load(f)

        # Order the rotations consistently
        rotations = []
        for bone_name in self.bone_order:
            # Handle cases where a bone in the order might not be in this specific sample
            rotation_quat = target_data["bones"].get(bone_name, [1.0, 0.0, 0.0, 0.0])
            rotations.extend(rotation_quat)

        rotations = np.array(rotations, dtype=np.float32)

        return torch.from_numpy(keypoints), torch.from_numpy(rotations)


# --- 2. Model Architecture ---

class PosePredictorMLP(nn.Module):
    """A simple MLP to predict bone quaternions from 2.5D keypoints."""

    def __init__(self, input_size, output_size):
        super(PosePredictorMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, HIDDEN_SIZE_1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_SIZE_2, HIDDEN_SIZE_3),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE_3, output_size)
        )

    def forward(self, x):
        x = self.layers(x)
        # Reshape the output to (batch_size, num_bones, 4)
        x = x.view(x.size(0), -1, 4)
        # L2-normalize each quaternion to ensure it's a valid rotation
        x = nn.functional.normalize(x, p=2, dim=2)
        # Flatten back to (batch_size, num_bones * 4) for the loss function
        x = x.view(x.size(0), -1)
        return x


# --- 3. Training Loop ---

def train_model():
    """Main function to initialize and train the model."""
    print("Starting training process...")

    # Check for device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Initialize Dataset and DataLoader ---
    print("Loading dataset...")
    pose_dataset = PoseDataset(dataset_dir=DATASET_DIR, bone_order_path=BONE_ORDER_PATH)
    train_loader = DataLoader(
        dataset=pose_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    # --- Initialize Model, Loss, and Optimizer ---
    output_size = len(pose_dataset.bone_order) * 4
    model = PosePredictorMLP(input_size=INPUT_SIZE, output_size=output_size).to(device)
    print("Model architecture:")
    print(model)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Main Training Loop ---
    print("\nStarting training loop...")
    model.train()  # Set the model to training mode

    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Since our dummy dataset is tiny, we print loss per epoch
        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss:.6f}")

    print("\nTraining complete.")

    # --- Save the trained model ---
    print(f"Saving model to {MODEL_OUTPUT_PATH}...")
    torch.save(model.state_dict(), MODEL_OUTPUT_PATH)
    print("Model saved successfully.")


# --- Main Execution ---
if __name__ == "__main__":
    train_model()
