from datasets import load_dataset
import os

# Use streaming to avoid downloading the entire dataset
dataset = load_dataset("chainyo/rvl-cdip", split="train", streaming=True)

print("Searching for invoice, form, and letter samples...")

# Target classes we want
target_classes = {
    4: 'form',
    6: 'invoice',
    7: 'letter'
}

# Track how many we've collected per class
class_counts = {name: 0 for name in target_classes.values()}
target_per_class = 334  # 334 * 3 = 1002 samples (slightly over 1000)

# Create directories
for class_name in target_classes.values():
    os.makedirs(f'data/train/{class_name}', exist_ok=True)

# Iterate through dataset and collect samples
total_collected = 0
for item in dataset:
    label_id = item['label']
    
    # Check if this is one of our target classes
    if label_id in target_classes:
        label_name = target_classes[label_id]
        
        # Check if we still need more of this class
        if class_counts[label_name] < target_per_class:
            # Save the image
            filename = f"{class_counts[label_name]}.png"
            item['image'].save(f'data/train/{label_name}/{filename}')
            
            class_counts[label_name] += 1
            total_collected += 1
            
            # Progress indicator
            if total_collected % 100 == 0:
                print(f"  Collected {total_collected} images so far...")
                print(f"    Current counts: {class_counts}")
    
    # Stop when we have enough of all classes
    if all(count >= target_per_class for count in class_counts.values()):
        break

print(f"\n✓ Successfully downloaded {total_collected} document images!")
print("\nFinal counts per class:")
for label, count in sorted(class_counts.items()):
    print(f"  {label}: {count}")