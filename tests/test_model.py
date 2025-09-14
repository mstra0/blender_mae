import unittest
import torch
import sys
import os

# Add the 'src' directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from train import PosePredictorMLP, INPUT_SIZE

class TestPosePredictorMLP(unittest.TestCase):

    def setUp(self):
        """Set up model parameters for testing."""
        self.input_size = INPUT_SIZE
        self.num_bones = 15
        self.output_size = self.num_bones * 4
        self.model = PosePredictorMLP(input_size=self.input_size, output_size=self.output_size)

    def test_model_initialization(self):
        """Test if the model is initialized correctly."""
        self.assertIsInstance(self.model, PosePredictorMLP)
        # Check if the final layer has the correct output size
        final_layer = self.model.layers[-1]
        self.assertEqual(final_layer.out_features, self.output_size)

    def test_forward_pass_output_shape(self):
        """Test the shape of the model's output."""
        batch_size = 4
        # Create a dummy input tensor
        dummy_input = torch.randn(batch_size, self.input_size)

        # Run the forward pass
        output = self.model(dummy_input)

        # Check the output shape
        self.assertEqual(output.shape, (batch_size, self.output_size))

    def test_forward_pass_quaternion_normalization(self):
        """Test if the output quaternions are L2-normalized."""
        batch_size = 4
        dummy_input = torch.randn(batch_size, self.input_size)

        # Run the forward pass
        output_flat = self.model(dummy_input)

        # Reshape to (batch_size, num_bones, 4) to check norms
        output_quats = output_flat.view(batch_size, self.num_bones, 4)

        # Calculate the L2 norm for each quaternion
        norms = torch.norm(output_quats, p=2, dim=2)

        # Check if all norms are close to 1.0
        self.assertTrue(torch.allclose(norms, torch.ones(batch_size, self.num_bones), atol=1e-6))

if __name__ == '__main__':
    unittest.main()
