import glob
import os

# 1. Define the path to your label files
folder_path = "dataset_detection/labels/train"

# 2. Define your class names based on ID
class_names = {
    0: "Angsana",
    1: "Coconut Palm",
    2: "Rain Tree",
    3: "Royal Palm"
}

# 3. Initialize counters
counts = {0: 0, 1: 0, 2: 0, 3: 0}
total_trees = 0

# 4. Find all .txt files in the folder
txt_files = glob.glob(os.path.join(folder_path, "*.txt"))

print(f"📂 Scanning {len(txt_files)} files in '{folder_path}'...\n")

# 5. Loop through every file
for file_path in txt_files:
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            
            # Skip empty lines
            if not parts:
                continue
            
            # The first number is the class ID
            try:
                class_id = int(parts[0])
                
                # Increment count if it's a valid class (0-3)
                if class_id in counts:
                    counts[class_id] += 1
                    total_trees += 1
                else:
                    print(f"⚠️ Warning: Found unknown class ID {class_id} in {file_path}")
            except ValueError:
                continue

# 6. Print the results
print("-" * 30)
print("📊 TREE COUNT RESULTS")
print("-" * 30)
for class_id, name in class_names.items():
    count = counts[class_id]
    print(f"{name:<15} (ID {class_id}): {count}")

print("-" * 30)
print(f"✅ GRAND TOTAL:    {total_trees}")
print("-" * 30)