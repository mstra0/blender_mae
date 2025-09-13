import torch
import json
import numpy as np
import os

# Import the MLP model class from the training script
from train import PosePredictorMLP, INPUT_SIZE

# --- Configuration ---
MODEL_PATH = "./pose_predictor.pth"
BONE_ORDER_PATH = "./bone_order.json"
OUTPUT_JSON_PATH = "./predicted_pose.json"

def run_inference():
    """
    Runs the inference process: loads the model, creates a dummy input,
    gets a prediction, and saves it to a JSON file.
    """
    print("Starting inference process...")

    # --- 1. Load Model and Bone Order ---

    # Check for device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the bone order created during training
    if not os.path.exists(BONE_ORDER_PATH):
        raise FileNotFoundError(f"Bone order file not found at {BONE_ORDER_PATH}. Please run train.py first.")
    with open(BONE_ORDER_PATH, 'r') as f:
        bone_order = json.load(f)

    num_bones = len(bone_order)
    output_size = num_bones * 4
    print(f"Loaded bone order for {num_bones} bones.")

    # Initialize the model
    model = PosePredictorMLP(input_size=INPUT_SIZE, output_size=output_size)

    # Load the trained weights
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train.py first.")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # Set the model to evaluation mode
    print("Model loaded successfully.")

    # --- 2. Simulate Preprocessing and Feature Assembly ---
    # In a real application, this would come from OpenPose and a Depth model.
    # Here, we just create a dummy input tensor.
    # This dummy data should be similar in range to the training data.
    dummy_keypoints_2_5d = np.random.rand(1, INPUT_SIZE).astype(np.float32)
    dummy_input_tensor = torch.from_numpy(dummy_keypoints_2_5d).to(device)
    print(f"Created a dummy input tensor of shape: {dummy_input_tensor.shape}")

    # --- 3. Run Prediction ---
    print("Running prediction...")
    with torch.no_grad(): # Inference does not require gradient calculation
        predicted_quats_flat = model(dummy_input_tensor)

    # Move tensor to CPU and convert to numpy array
    predicted_quats_flat = predicted_quats_flat.cpu().numpy().flatten()

    # Reshape to (num_bones, 4)
    predicted_quats = predicted_quats_flat.reshape(num_bones, 4)
    print("Prediction successful.")

    # --- 4. Format and Save Output ---
    output_data = {"bones": {}}
    for i, bone_name in enumerate(bone_order):
        # Convert numpy array to a list for JSON serialization
        output_data["bones"][bone_name] = predicted_quats[i].tolist()

    with open(OUTPUT_JSON_PATH, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Prediction saved to {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    run_inference()
