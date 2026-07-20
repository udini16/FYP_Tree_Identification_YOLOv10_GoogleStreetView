import os
import sys
import io
import re
from ultralytics import YOLO

# ==============================================================================
# 🛠️ CONFIGURATION
# ==============================================================================
TRAINED_MODEL_PATH = "runs/train_streetview/yolov10x_640_streetview_v3/weights/best.pt" 
DATA_CONFIG = "dataset_detection/data.yaml"

# Auto-detect save folder
SAVE_DIR = os.path.dirname(os.path.dirname(TRAINED_MODEL_PATH))
REPORT_FILENAME = "final_accuracy_result.txt"
# ==============================================================================

def generate_failproof_report():
    if not os.path.exists(TRAINED_MODEL_PATH):
        print(f"❌ Error: Model not found at {TRAINED_MODEL_PATH}")
        return

    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"🔄 Loading model: {TRAINED_MODEL_PATH}...")
    model = YOLO(TRAINED_MODEL_PATH)

    print("📊 Running validation (Capturing output)...")

    # 1. Capture BOTH stdout and stderr (just in case)
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    sys.stdout = captured_out
    sys.stderr = captured_err

    try:
        model.val(data=DATA_CONFIG, split='val', verbose=True)
    except Exception as e:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        print(f"❌ Error during validation: {e}")
        return
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    # 2. Combine output and remove color codes
    full_output = captured_out.getvalue() + "\n" + captured_err.getvalue()
    ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
    clean_text = ansi_escape.sub('', full_output)

    # 3. Extract Rows using Pattern Matching (Regex)
    final_rows = []
    
    # Define our manual header (since the real one often gets lost)
    header = f"{'Class':>20} {'Images':>10} {'Instances':>10} {'Box(P':>10} {'R':>10} {'mAP50':>10} {'mAP50-95)':>10}"
    final_rows.append(header)

    lines = clean_text.splitlines()
    for line in lines:
        stripped = line.strip()
        
        # A valid data row typically looks like:
        # "Name   100   200   0.95   0.84   0.90   0.65"
        # Regex explanation:
        #   \s+           -> space
        #   [\d\.]+\s*$   -> ends with a number (like 0.574)
        
        # Check if line ends with a number and has at least 4 numbers in it
        numbers = re.findall(r'[\d\.]+', stripped)
        
        # Valid rows usually have at least 6 numbers (Images, Inst, P, R, mAP, mAP95)
        # And they shouldn't be "scanning" lines or "Speed" lines
        if len(numbers) >= 6 and "Speed" not in stripped and "val:" not in stripped:
            
            # Additional check: Does it start with "all" or a class name?
            # We filter out lines that contain "/" (like 1/22) which are progress bars
            if "/" not in stripped:
                final_rows.append(line)

    # 4. Save to File
    report_path = os.path.join(SAVE_DIR, REPORT_FILENAME)
    
    # If we only have the header, something went wrong, but we save what we have.
    table_str = "\n".join(final_rows)

    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"Final Accuracy Report for: {TRAINED_MODEL_PATH}\n")
            f.write("=" * 100 + "\n")
            f.write(table_str)
            f.write("\n" + "=" * 100 + "\n")
        
        print(f"\n✅ Success! Report saved to:\n   {report_path}")
        print("\n--- PREVIEW ---")
        print(table_str)
        print("---------------")
        
    except Exception as e:
        print(f"❌ Error saving file: {e}")

if __name__ == "__main__":
    generate_failproof_report()