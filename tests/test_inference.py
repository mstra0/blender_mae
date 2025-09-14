import unittest
from unittest.mock import patch
import os
import json
import shutil
import torch
import sys

# Add the 'src' directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from run_inference import run_inference
# We need the model class to create a dummy model file
from train import PosePredictorMLP, INPUT_SIZE

class TestInferenceScript(unittest.TestCase):

    def setUp(self):
        """Set up a temporary directory and dummy files."""
        self.test_dir = "test_inference_temp"
        os.makedirs(self.test_dir, exist_ok=True)

        self.model_path = os.path.join(self.test_dir, "test_model.pth")
        self.bone_order_path = os.path.join(self.test_dir, "bone_order.json")
        self.output_path = os.path.join(self.test_dir, "output.json")

        # Create a dummy bone order file
        self.bone_order = ["hip", "spine", "head"]
        with open(self.bone_order_path, 'w') as f:
            json.dump(self.bone_order, f)

        # Create and save a dummy model state dict
        output_size = len(self.bone_order) * 4
        dummy_model = PosePredictorMLP(input_size=INPUT_SIZE, output_size=output_size)
        torch.save(dummy_model.state_dict(), self.model_path)

    def tearDown(self):
        """Clean up the temporary directory."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @patch('src.run_inference.OUTPUT_JSON_PATH', new_callable=property(lambda: TestInferenceScript.instance.output_path))
    @patch('src.run_inference.BONE_ORDER_PATH', new_callable=property(lambda: TestInferenceScript.instance.bone_order_path))
    @patch('src.run_inference.MODEL_PATH', new_callable=property(lambda: TestInferenceScript.instance.model_path))
    def test_run_inference_smoke_test(self):
        """
        Smoke test for the run_inference function.
        Checks if it runs and creates a correctly formatted output file.
        """
        TestInferenceScript.instance = self

        try:
            # Run the inference function
            run_inference()

            # Check if the output file was created
            self.assertTrue(os.path.exists(self.output_path))

            # Check the content of the output file
            with open(self.output_path, 'r') as f:
                output_data = json.load(f)

            # Verify the structure
            self.assertIn("bones", output_data)
            self.assertEqual(set(output_data["bones"].keys()), set(self.bone_order))

            # Verify the content of a bone
            first_bone = self.bone_order[0]
            self.assertIsInstance(output_data["bones"][first_bone], list)
            self.assertEqual(len(output_data["bones"][first_bone]), 4)

        except Exception as e:
            self.fail(f"run_inference() raised an exception unexpectedly: {e}")

if __name__ == '__main__':
    unittest.main()
