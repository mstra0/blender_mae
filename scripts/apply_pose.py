import bpy
import json
import os
from mathutils import Quaternion

# --- Configuration ---
# NOTE: These settings are assumptions. You may need to adjust them.

# The name of the armature object in your Blender scene.
ARMATURE_NAME = "rig"

# The path to the JSON file containing the predicted pose.
# This path should be relative to where you run Blender from,
# or an absolute path.
PREDICTED_POSE_JSON = "./predicted_pose.json"


def apply_pose_from_json(json_path, armature_name):
    """
    Loads bone rotations from a JSON file and applies them to an armature.

    This script is intended to be run within Blender's scripting environment.
    """
    print(f"Attempting to apply pose from: {json_path}")

    # --- 1. Load the Pose Data ---
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at '{json_path}'")
        return

    with open(json_path, 'r') as f:
        pose_data = json.load(f)

    bones_to_rotate = pose_data.get("bones")
    if not bones_to_rotate:
        print("Error: JSON file does not contain a 'bones' dictionary.")
        return

    # --- 2. Get the Armature ---
    armature = bpy.data.objects.get(armature_name)
    if not armature:
        print(f"Error: Armature object named '{armature_name}' not found in the scene.")
        return

    if armature.type != 'ARMATURE':
        print(f"Error: Object '{armature_name}' is not an Armature.")
        return

    # --- 3. Apply the Rotations ---
    # Ensure the armature is in Pose Mode to apply rotations
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='POSE')

    print(f"Found {len(bones_to_rotate)} bones in the JSON file. Applying rotations...")

    for bone_name, quat_list in bones_to_rotate.items():
        pose_bone = armature.pose.bones.get(bone_name)

        if pose_bone:
            # Create a Quaternion object from the list [w, x, y, z]
            rotation_quat = Quaternion(quat_list)

            # Apply the rotation
            pose_bone.rotation_quaternion = rotation_quat
            # print(f"  - Rotated bone: {bone_name}") # Uncomment for verbose logging
        else:
            print(f"  - Warning: Bone '{bone_name}' not found in the armature '{armature_name}'.")

    # Update the scene to show the new pose
    bpy.context.view_layer.update()

    # It's good practice to return to Object Mode
    bpy.ops.object.mode_set(mode='OBJECT')

    print("Pose applied successfully.")


if __name__ == "__main__":
    # To run this script directly from Blender's text editor, just press "Run Script".
    # It will use the configuration variables defined at the top of the file.
    absolute_json_path = os.path.abspath(PREDICTED_POSE_JSON)
    apply_pose_from_json(json_path=absolute_json_path, armature_name=ARMATURE_NAME)
