import base64
import os
import argparse
from pathlib import Path

def image_to_base64(image_path):
    """Converts an image file to a base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
            return encoded_string
    except Exception as e:
        return f"Error: {e}"

def main():
    parser = argparse.ArgumentParser(description="Convert image to base64 string")
    parser.add_argument("input", help="Path to the image file")
    parser.add_argument("-o", "--output", help="Path to save the base64 string (optional)")
    parser.add_argument("-p", "--prefix", default=True, action="store_true", help="Include data URI prefix (e.g., data:image/jpeg;base64,)")

    args = parser.parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"File not found: {args.input}")
        return

    b64_str = image_to_base64(input_path)
    
    if args.prefix:
        ext = input_path.suffix.lower().replace('.', '')
        if ext == 'jpg': ext = 'jpeg'
        b64_str = f"data:image/{ext};base64,{b64_str}"

    if args.output:
        with open(args.output, "w") as f:
            f.write(b64_str)
        print(f"Base64 string saved to: {args.output}")
    else:
        # Print first 100 chars and last 100 chars if it's too long
        if len(b64_str) > 200:
            print(f"{b64_str[:100]}...{b64_str[-100:]}")
            print(f"\nTotal length: {len(b64_str)} characters")
            print("Use -o to save the full string to a file.")
        else:
            print(b64_str)

if __name__ == "__main__":
    main()

# # In ra màn hình (rút gọn nếu quá dài)
# python misc/img2b64.py path/to/image.jpg

# # Lưu ra file txt
# python misc/img2b64.py path/to/image.jpg -o result.txt

# # Thêm tiền tố data URI (dùng cho web/html)
# python misc/img2b64.py path/to/image.jpg -p -o result.txt