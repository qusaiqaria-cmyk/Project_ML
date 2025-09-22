# convert_to_rgb.py
import os
from PIL import Image

def convert_all_images_to_rgb(directory):
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('jpg', 'png', 'jpeg')):
                path = os.path.join(root, file)
                try:
                    img = Image.open(path)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        img.save(path)
                        print(f"Converted {path} to RGB")
                except Exception as e:
                    print(f"Error processing {path}: {e}")

# تحويل جميع الصور في مجلد البيانات
convert_all_images_to_rgb('data/plantvillage')