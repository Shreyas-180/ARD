import os
from PIL import Image

# config
# point to the main folder -- will clean everything inside (Explicit, Safe, Borderline)
TARGET_FOLDER = r"D:\data_project_insta\dataset_sorted"

# ratio rules
MIN_RATIO = 0.45   # rejects extremely thin "spaghetti" images
MAX_RATIO = 0.82   # rejects squares & horizontals (keeps 9:16, 2:3, 3:4, 4:5)

# resolution rules (optional but recommended for training)
MIN_WIDTH = 512
MIN_HEIGHT = 512

def is_valid_image(filepath):
    try:
        with Image.open(filepath) as img:
            w, h = img.size
            
            # too small?
            if w < MIN_WIDTH or h < MIN_HEIGHT:
                return False, "Too Small"

            # horizontal or bad ratio?
            ratio = w / h
            if not (MIN_RATIO <= ratio <= MAX_RATIO):
                return False, f"Bad Ratio ({ratio:.2f})"

            return True, "OK"
    except Exception:
        return False, "Corrupt File"

print(f"Starting purge in: {TARGET_FOLDER}")
print("------------------------------------------------")

deleted_count = 0
kept_count = 0
errors = 0

# os.walk goes into every sub-folder automatically
for root, dirs, files in os.walk(TARGET_FOLDER):
    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            filepath = os.path.join(root, filename)
            
            valid, reason = is_valid_image(filepath)
            
            if not valid:
                try:
                    os.remove(filepath)
                    deleted_count += 1
                    # same line to avoid spamming the console
                    print(f"Deleted: {reason} - {filename}", end="\r") 
                except:
                    errors += 1
            else:
                kept_count += 1

print("\n\n" + "-"*40)
print(f"Done.")
print(f"Kept:    {kept_count} images")
print(f"Deleted: {deleted_count} images")
print(f"Errors:  {errors}")
print("-"*40)