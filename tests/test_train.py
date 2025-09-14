import unittest
from unittest.mock import patch
import os
import json
import shutil
import sys

# Add the 'src' directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

# We need to import the function to be tested
from train import train_model

class TestTrainScript(unittest.TestCase):

    def setUp(self):
        """Set up a temporary directory and a dummy dataset."""
        self.test_dir = "test_train_temp"
        self.dataset_dir = os.path.join(self.test_dir, "dataset")
        self.model_path = os.path.join(self.test_dir, "test_model.pth")
        self.bone_order_path = os.path.join(self.test_dir, "bone_order.json")

        os.makedirs(self.dataset_dir, exist_ok=True)

        # Create a single dummy data sample
        sample_dir = os.path.join(self.dataset_dir, "sample_0")
        os.makedirs(sample_dir, exist_ok=True)

        keypoints = {"keypoints": [[0.1] * 3] * 18} # 18 keypoints
        with open(os.path.join(sample_dir, "source_keypoints_2.5d.json"), 'w') as f:
            json.dump(keypoints, f)

        rotations = {"bones": {"hip": [1.0, 0.0, 0.0, 0.0]}}
        with open(os.path.join(sample_dir, "target_rotations_3d.json"), 'w') as f:
            json.dump(rotations, f)

    def tearDown(self):
        """Clean up the temporary directory."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @patch('src.train.EPOCHS', 1) # Run for only 1 epoch
    @patch('src.train.BATCH_SIZE', 1)
    @patch('src.train.MODEL_OUTPUT_PATH', new_callable=property(lambda: TestTrainScript.instance.model_path))
    @patch('src.train.BONE_ORDER_PATH', new_callable=property(lambda: TestTrainScript.instance.bone_order_path))
    @patch('src.train.DATASET_DIR', new_callable=property(lambda: TestTrainScript.instance.dataset_dir))
    def test_train_model_smoke_test(self):
        """
        Smoke test for the train_model function.
        Checks if it runs to completion and creates a model file.
        """
        # A bit of a hack to make the class instance's paths available to the patch decorators
        TestTrainScript.instance = self

        try:
            # Run the training function
            train_model()

            # Check if the model file was created
            self.assertTrue(os.path.exists(self.model_path))
            # Check if the bone order file was created
            self.assertTrue(os.path.exists(self.bone_order_path))

        except Exception as e:
            self.fail(f"train_model() raised an exception unexpectedly: {e}")

if __name__ == '__main__':
    unittest.main()
