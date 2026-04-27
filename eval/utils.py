import base64
import os
import re
import requests
import json
from typing import List, Dict, Any

def strip_html_tags(text: str) -> str:
    """Remove HTML tags from text and return plain text."""
    if not text:
        return ""
    # Remove HTML tags
    clean = re.sub(r'<[^>]+>', '', text)
    # Unescape common HTML entities
    import html
    clean = html.unescape(clean)
    return clean

def image_to_base64(image_path: str) -> str:
    """Converts an image file to a base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_ocr_prediction(image_path: str, api_url: str, model_name: str = "lightonai/LightOnOCR-2-1B") -> str:
    """Gets OCR prediction from the API."""
    # LightOnOCR API can take base64 or URL. Given the user's curl uses a URL, 
    # but for local evaluation we usually have local files, we'll use base64 if possible
    # or assume the user has a way to provide URLs. 
    # The curl example showed an image_url.
    
    # Check if image_path is a URL or local path
    if image_path.startswith(('http://', 'https://')):
        img_data = {"url": image_path}
    else:
        # For local files, we'll convert to base64 data URI
        b64_str = image_to_base64(image_path)
        ext = os.path.splitext(image_path)[1].lower().replace('.', '')
        if ext == 'jpg': ext = 'jpeg'
        img_data = {"url": f"data:image/{ext};base64,{b64_str}"}

    payload = {
        # "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": img_data
                    },
                    {
                        "type": "text",
                        "text": "Perform OCR for Vietnamese"
                    }
                ]
            }
        ],
        "temperature": 0,
        "max_tokens": 10000
    }
    
    headers = {'Content-Type': 'application/json'}
    
    try:
        response = requests.post(api_url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f"Error calling OCR API for {image_path}: {e}")
        return ""

def preprocess_text(text: str) -> str:
    """Preprocesses text for metric calculation (e.g., lowercasing, stripping)."""
    if not text:
        return ""
    # Standard normalization: strip, merge multiple spaces
    return " ".join(text.strip().split())

def load_labels(labels_path: str) -> List[Dict[str, str]]:
    """Loads image paths and labels from labels.txt, assuming each line is 'path\tlabel'."""
    data = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or '\t' not in line:
                continue
            parts = line.split('\t', 1)
            data.append({"image_path": parts[0], "label": parts[1]})
    return data
