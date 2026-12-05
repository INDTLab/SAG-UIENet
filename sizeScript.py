import os
from PIL import Image
'''
    修改图片大小的脚本文件
'''
def resize_and_convert_images(folder_path, target_size=(240, 240), output_format="PNG"):
    """
    Resize all image files in the folder to the specified size and save them as .jpg.

    :param folder_path: Path to the folder containing the files.
    :param target_size: Tuple specifying the target size (width, height).
    :param output_format: The output format for the resized images (default is JPEG).
    """
# Ensure the folder exists
    if not os.path.exists(folder_path):
        print(f"Folder '{folder_path}' does not exist.")
        return

# Supported image formats
    image_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")

# Process each file in the folder
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)

# Check if the file is an image
        if file_name.lower().endswith(image_extensions):
            try:
# Open the image
                with Image.open(file_path) as img:
# Resize the image
                    resized_img = img.resize(target_size)
# Save as .jpg in the same location, overwriting the original
                    output_file_path = os.path.splitext(file_path)[0] + ".jpg"
                    resized_img.save(output_file_path, format=output_format)
                    print(f"Processed and saved: {output_file_path}")
            except Exception as e:
                print(f"Error processing file '{file_name}': {e}")
        else:
            print(f"Skipping non-image file: {file_name}")

# Example usage
folder_path = "/data1/qinghe/End_to_end_Yolov11_Improve/results/USIS10K_1/single_image_results/"  # Replace with your folder path
resize_and_convert_images(folder_path)
