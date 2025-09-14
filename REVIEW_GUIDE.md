# Manual Review Guide: 2.5D to 3D Pose Predictor

This document provides a guide for manually reviewing the codebase of this pose prediction project. It outlines the project's structure, explains the data pipeline, and offers suggestions on what to look for during a code review.

## 1. Project Structure

The repository is organized into the following key directories:

-   `src/`: Contains the core Python source code for the machine learning model.
    -   `train.py`: Script to define the model architecture, load the dataset, and run the training process.
    -   `run_inference.py`: Script to load the trained model, run a prediction on sample data, and save the output.
-   `scripts/`: Contains utility and application scripts.
    -   `generate_dataset.py`: (Assumed) A script to generate the training data.
    -   `apply_pose.py`: A Blender script to apply the predicted 3D pose to an armature.
    -   `inspect_blend.py`: (Assumed) A script to inspect or debug Blender-related data.
-   `dataset/`: The default directory for storing training samples. Each sample is a subdirectory containing keypoints and rotation data.
-   `tests/`: Contains unit tests for the different components of the project (data loading, model, etc.).
-   `resources/`: Contains resource files, like the `rigged_human.blend` file.
-   `pose_predictor.pth`: The default output path for the trained model weights.
-   `predicted_pose.json`: The default output path for the inference script.
-   `bone_order.json`: A file generated during training to ensure a consistent output order for the bones.

## 2. How It Works: The Pipeline

The project operates in four main stages:

### Stage 1: Dataset Generation

-   **Goal:** Create a dataset of corresponding 2.5D keypoints and 3D bone rotations.
-   **Process:** The `scripts/generate_dataset.py` script is likely responsible for this. It would process 3D animation data (e.g., from a `.blend` file) to extract 2.5D keypoints (simulating an output from a system like OpenPose + a depth camera) and the ground-truth 3D rotation quaternions for each bone in the armature.

### Stage 2: Model Training

-   **Script:** `src/train.py`
-   **Goal:** Train a neural network to predict the 3D rotations from the 2.5D keypoints.
-   **Process:**
    1.  `PoseDataset` loads the data from the `dataset/` directory.
    2.  It determines a consistent bone order and saves it to `bone_order.json`.
    3.  A Multi-Layer Perceptron (MLP) model (`PosePredictorMLP`) is defined.
    4.  The script trains the model using the loaded data and saves the trained weights to `pose_predictor.pth`.

### Stage 3: Inference

-   **Script:** `src/run_inference.py`
-   **Goal:** Use the trained model to make a prediction.
-   **Process:**
    1.  The script loads the saved model weights (`pose_predictor.pth`) and the bone order (`bone_order.json`).
    2.  It creates a **dummy** input tensor of 2.5D keypoints. In a real application, this data would come from an external source.
    3.  The model predicts the rotation quaternions for each bone.
    4.  The output is saved to `predicted_pose.json`.

### Stage 4: Applying the Pose

-   **Script:** `scripts/apply_pose.py`
-   **Goal:** Visualize the predicted pose on a 3D model in Blender.
-   **Process:**
    1.  This script is run from within Blender's scripting environment.
    2.  It reads the `predicted_pose.json` file.
    3.  It finds the specified armature in the Blender scene.
    4.  It applies the rotation quaternions to each corresponding bone in the armature.

## 3. How to Run the Pipeline

To run the full process from training to visualization, follow these steps:

1.  **Set up Environment:**
    -   Ensure you have Python and Blender installed.
    -   Install the required Python packages. A `requirements.txt` file is not present, but based on the imports, you will need:
        ```bash
        pip install torch numpy
        ```

2.  **Generate Dataset:** (If `generate_dataset.py` is fully implemented)
    ```bash
    python scripts/generate_dataset.py
    ```

3.  **Train the Model:**
    ```bash
    python src/train.py
    ```
    -   **Expected Output:** This will create `pose_predictor.pth` and `bone_order.json`.

4.  **Run Inference:**
    ```bash
    python src/run_inference.py
    ```
    -   **Expected Output:** This will create `predicted_pose.json` using the model from the previous step.

5.  **Apply Pose in Blender:**
    a. Open the `resources/rigged_human.blend` file in Blender.
    b. Open the Scripting workspace.
    c. Open the `scripts/apply_pose.py` file in the text editor.
    d. Make sure the `PREDICTED_POSE_JSON` path in the script is correct relative to where you launched Blender.
    e. Click the "Run Script" button (play icon). The rig in the 3D viewport should update to the predicted pose.

## 4. What to Look For During Manual Review

### Code Logic and Correctness

-   **`src/train.py`:**
    -   **Dataset Loading:** Does `PoseDataset` correctly handle cases where a bone might be missing from a sample? (It currently defaults to an identity quaternion, which is a reasonable approach).
    -   **Normalization:** The model normalizes the output quaternions. Is this mathematically sound? (Yes, L2 normalization ensures the quaternion represents a valid rotation).
    -   **Loss Function:** `MSELoss` is used. Is this the best choice for comparing quaternions? (Cosine similarity or a dedicated quaternion distance metric might be more appropriate, but MSE is a common starting point).
-   **`src/run_inference.py`:**
    -   **Dummy Data:** The inference script uses random data. How well does this represent real input? For a robust test, it would be better to use an actual sample from the dataset.
    -   **Model Mode:** The script correctly sets `model.eval()` and uses `torch.no_grad()`. This is good practice.
-   **`scripts/apply_pose.py`:**
    -   **Error Handling:** Does the script handle missing files or a missing armature gracefully? (Yes, it prints error messages).
    -   **Bone Mapping:** The script relies on bone names matching exactly between the JSON file and the Blender armature. Is this robust enough?

### General Code Quality

-   **Configuration:** Key paths and hyperparameters are hard-coded at the top of each file. For a larger project, consider using a centralized configuration file (e.g., YAML or a dedicated `config.py`).
-   **Comments and Docstrings:** Are the comments clear and accurate? Do the functions have docstrings explaining their purpose, arguments, and returns?
-   **Dependencies:** The project dependencies are not formally listed in a `requirements.txt` file. This should be added for easier setup.
-   **Testing:** The `tests/` directory exists, but the implementation of these tests should be reviewed to ensure they provide meaningful coverage.
