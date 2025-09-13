import bpy
import bpy_extras
import json
import os
import math
import random
from mathutils import Vector, Quaternion

# --- Configuration ---
# NOTE: These settings are assumptions. You may need to adjust them based on
# the specifics of your .blend file.

# --- File paths ---
# Assumes the script is run from the root of the project directory.
# The .blend file should be in the 'resources' subdirectory.
blend_file_path = os.path.abspath("./resources/rigged_human.blend")
# The generated dataset will be saved in the 'dataset' subdirectory.
output_dir = os.path.abspath("./dataset")

# --- Dataset parameters ---
num_samples = 100  # Number of (source, target) pairs to generate.

# --- Object Names ---
# The names of the armature and camera objects in the .blend file.
# You can find these names in Blender's outliner.
ARMATURE_NAME = "rig"
CAMERA_NAME = "Camera"

# --- Bone & Keypoint Configuration ---
# List of bone names that will be randomly rotated.
# These names must match the bone names in your armature.
# You can find bone names in Blender's properties editor under the armature tab.
CONTROLLABLE_BONES = [
    "upper_arm.L", "upper_arm.R",
    "forearm.L", "forearm.R",
    "thigh.L", "thigh.R",
    "shin.L", "shin.R",
    "spine", "neck", "head"
]

# Mapping from OpenPose keypoint index to a bone name and a location (head/tail).
# This mapping defines which bone's position corresponds to which OpenPose keypoint.
# You may need to adjust this based on your character's rig.
# The 18 keypoints are in the standard OpenPose body layout.
KEYPOINT_MAPPING = {
    0: ("head", "tail"),      # Nose
    1: ("neck", "head"),      # Neck
    2: ("upper_arm.R", "head"), # RShoulder
    3: ("forearm.R", "head"),   # RElbow
    4: ("forearm.R", "tail"),   # RWrist
    5: ("upper_arm.L", "head"), # LShoulder
    6: ("forearm.L", "head"),   # LElbow
    7: ("forearm.L", "tail"),   # LWrist
    8: ("thigh.R", "head"),     # RHip
    9: ("shin.R", "head"),      # RKnee
    10: ("shin.R", "tail"),     # RAnkle
    11: ("thigh.L", "head"),     # LHip
    12: ("shin.L", "head"),      # LKnee
    13: ("shin.L", "tail"),     # LAnkle
    14: ("head", "tail"),     # REye (approximated with head)
    15: ("head", "tail"),     # LEye (approximated with head)
    16: ("head", "tail"),     # REar (approximated with head)
    17: ("head", "tail")      # LEar (approximated with head)
}


def generate_dataset():
    """
    Main function to generate the synthetic dataset.
    This script should be run via Blender in background mode, e.g.:
    blender --background --python scripts/generate_dataset.py
    """
    # --- Setup ---
    # Clean up the output directory if it exists
    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # Load the specified .blend file
    bpy.ops.wm.open_mainfile(filepath=blend_file_path)

    # Get the main objects from the scene
    armature = bpy.data.objects.get(ARMATURE_NAME)
    if not armature:
        raise Exception(f"Armature object named '{ARMATURE_NAME}' not found. Please check the ARMATURE_NAME config.")

    camera = bpy.data.objects.get(CAMERA_NAME)
    if not camera:
        raise Exception(f"Camera object named '{CAMERA_NAME}' not found. Please check the CAMERA_NAME config.")

    # Ensure the scene is up-to-date
    bpy.context.view_layer.update()

    # --- Main Generation Loop ---
    for i in range(num_samples):
        print(f"Generating sample {i+1}/{num_samples}...")

        # Create a directory for the current sample
        sample_dir = os.path.join(output_dir, f"{i:05d}")
        os.makedirs(sample_dir)

        # --- 1. Randomize Pose and Store Target Rotations ---
        target_rotations = {"bones": {}}

        # Set the armature to Pose Mode
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode='POSE')

        for bone_name in CONTROLLABLE_BONES:
            bone = armature.pose.bones.get(bone_name)
            if bone:
                # Define a plausible rotation range.
                # This helps in generating human-like poses.
                # These are just example ranges, tweak as needed.
                rand_rotation = Quaternion((random.uniform(0.5, 1.0),
                                            random.uniform(-0.5, 0.5),
                                            random.uniform(-0.5, 0.5),
                                            random.uniform(-0.5, 0.5)))
                rand_rotation.normalize()
                bone.rotation_quaternion = rand_rotation

                # Store the ground truth rotation
                quat = bone.rotation_quaternion
                target_rotations["bones"][bone_name] = [quat.w, quat.x, quat.y, quat.z]
            else:
                print(f"Warning: Controllable bone '{bone_name}' not found in armature.")

        # Update the scene to reflect the new pose
        bpy.context.view_layer.update()

        # Save the target rotations to a JSON file
        target_path = os.path.join(sample_dir, "target_rotations_3d.json")
        with open(target_path, 'w') as f:
            json.dump(target_rotations, f, indent=2)

        # --- 2. Generate Source 2.5D Keypoints ---
        source_keypoints = {"keypoints": []}

        # Get all 18 keypoint 3D coordinates from the posed armature
        keypoints_3d_coords = [None] * 18
        for keypoint_index, (bone_name, loc_type) in KEYPOINT_MAPPING.items():
            pose_bone = armature.pose.bones.get(bone_name)
            if pose_bone:
                # Get the bone's head or tail location in world space
                if loc_type == "head":
                    coord_3d = armature.matrix_world @ pose_bone.head
                else:  # "tail"
                    coord_3d = armature.matrix_world @ pose_bone.tail
                keypoints_3d_coords[keypoint_index] = coord_3d
            else:
                print(f"Warning: Keypoint bone '{bone_name}' not found in armature.")

        # Project the 3D coordinates to 2.5D (2D camera view + depth)
        scene = bpy.context.scene
        cam_location = camera.matrix_world.translation

        for coord_3d in keypoints_3d_coords:
            if coord_3d:
                # Project 3D point to normalized 2D camera space
                co_2d = bpy_extras.object_utils.world_to_camera_view(scene, camera, coord_3d)

                # Calculate depth as the Euclidean distance from the camera
                depth = (coord_3d - cam_location).length

                source_keypoints["keypoints"].append([co_2d.x, co_2d.y, depth])
            else:
                # If a bone was not found, add a placeholder value
                source_keypoints["keypoints"].append([0.0, 0.0, 0.0])

        # Save the source keypoints to a JSON file
        source_path = os.path.join(sample_dir, "source_keypoints_2.5d.json")
        with open(source_path, 'w') as f:
            json.dump(source_keypoints, f, indent=2)

    # Revert to Object Mode after finishing
    bpy.ops.object.mode_set(mode='OBJECT')

    print("\nDataset generation complete.")
    print(f"Generated {num_samples} samples in '{output_dir}'")


if __name__ == "__main__":
    generate_dataset()
