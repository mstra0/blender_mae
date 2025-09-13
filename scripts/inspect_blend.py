import bpy
import json
import os

# --- Configuration ---
# File paths
blend_file_path = os.path.abspath("./resources/rigged_human.blend")


def inspect_blend_file():
    """Prints information about the blend file."""
    # Load the blend file
    bpy.ops.wm.open_mainfile(filepath=blend_file_path)

    # --- Print Object Names ---
    print("--- Objects ---")
    for obj in bpy.data.objects:
        print(f"- {obj.name} (Type: {obj.type})")

    # --- Print Armature and Bone Names ---
    armature = next((obj for obj in bpy.data.objects if obj.type == 'ARMATURE'), None)

    if armature:
        print("\n--- Armature Found ---")
        print(f"Armature Name: {armature.name}")
        print("\n--- Bones ---")
        for bone in sorted(armature.data.bones.keys()):
            print(f"- {bone}")
    else:
        print("\n--- No Armature Found ---")


if __name__ == "__main__":
    inspect_blend_file()
