import unittest
import os
import json
import shutil
import torch
import numpy as np
import sys

# Add the 'src' directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from train import PoseDataset

class TestPoseDataset(unittest.TestCase):

    def setUp(self):
        """Set up a temporary directory and dummy dataset."""
        self.test_dir = "test_dataset_temp"
        self.bone_order_path = os.path.join(self.test_dir, "bone_order.json")
        os.makedirs(self.test_dir, exist_ok=True)

        # Create dummy data for two samples
        self.sample_bones = {
            "hip": [1.0, 0.0, 0.0, 0.0],
            "spine": [0.9, 0.1, 0.0, 0.0],
            "head": [0.8, 0.2, 0.1, 0.0]
        }
        self.sorted_bones = sorted(self.sample_bones.keys())

        for i in range(2):
            sample_dir = os.path.join(self.test_dir, f"sample_{i}")
            os.makedirs(sample_dir, exist_ok=True)

            # Dummy source keypoints (18, 3)
            keypoints = {"keypoints": np.random.rand(18, 3).tolist()}
            with open(os.path.join(sample_dir, "source_keypoints_2.5d.json"), 'w') as f:
                json.dump(keypoints, f)

            # Dummy target rotations
            rotations = {"bones": self.sample_bones}
            with open(os.path.join(sample_dir, "target_rotations_3d.json"), 'w') as f:
                json.dump(rotations, f)

    def tearDown(self):
        """Clean up the temporary directory."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_dataset_initialization_and_bone_order(self):
        """Test if the dataset initializes and creates the bone order file."""
        dataset = PoseDataset(dataset_dir=self.test_dir, bone_order_path=self.bone_order_path)

        # Check if bone_order.json was created
        self.assertTrue(os.path.exists(self.bone_order_path))

        # Check the content of the bone order
        with open(self.bone_order_path, 'r') as f:
            saved_bone_order = json.load(f)
        self.assertEqual(saved_bone_order, self.sorted_bones)
        self.assertEqual(dataset.bone_order, self.sorted_bones)

    def test_dataset_length(self):
        """Test if the dataset reports the correct length."""
        dataset = PoseDataset(dataset_dir=self.test_dir, bone_order_path=self.bone_order_path)
        self.assertEqual(len(dataset), 2)

    def test_getitem(self):
        """Test if __getitem__ returns correctly shaped and typed tensors."""
        dataset = PoseDataset(dataset_dir=self.test_dir, bone_order_path=self.bone_order_path)
        keypoints, rotations = dataset[0]

        # Check types
        self.assertIsInstance(keypoints, torch.Tensor)
        self.assertIsInstance(rotations, torch.Tensor)

        # Check shapes
        self.assertEqual(keypoints.shape, (18 * 3,))
        self.assertEqual(rotations.shape, (len(self.sorted_bones) * 4,))

        # Check dtypes
        self.assertEqual(keypoints.dtype, torch.float32)
        self.assertEqual(rotations.dtype, torch.float32)

    def test_getitem_content(self):
        """Test the content of the returned rotations tensor."""
        dataset = PoseDataset(dataset_dir=self.test_dir, bone_order_path=self.bone_order_path)
        _, rotations = dataset[0]

        expected_rotations = []
        for bone_name in self.sorted_bones:
            expected_rotations.extend(self.sample_bones[bone_name])

        expected_tensor = torch.tensor(expected_rotations, dtype=torch.float32)
        self.assertTrue(torch.equal(rotations, expected_tensor))

if __name__ == '__main__':
    unittest.main()
