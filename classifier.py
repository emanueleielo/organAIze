import os
import re
import shutil
import torch
from PIL import Image
from utils import load_clip_model

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')

_clip = None


def get_clip():
    """Load the CLIP processor and model on first use and cache them."""
    global _clip
    if _clip is None:
        _clip = load_clip_model()
    return _clip


def tag_folder_name(tag):
    """Turn a user-entered tag into a single, safe folder name.

    Path separators and characters invalid on common filesystems are replaced,
    so a tag such as "../x" or "a/b" cannot write outside the output folder.
    """
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", tag).strip().strip(".")
    return name or "untagged"


def unique_path(folder, filename):
    """Return a path in folder for filename that does not overwrite an existing file."""
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(folder, filename)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{stem}_{counter}{ext}")
        counter += 1
    return candidate


def find_images(input_folder, recursive, exclude_folder=None):
    """Return the sorted paths of the supported image files in input_folder.

    In recursive mode, exclude_folder (typically the output folder) is not
    descended into, so images that were already sorted are not picked up again.
    """
    if recursive:
        excluded = os.path.realpath(exclude_folder) if exclude_folder else None
        paths = []
        for root, dirs, files in os.walk(input_folder):
            dirs[:] = [d for d in dirs if os.path.realpath(os.path.join(root, d)) != excluded]
            paths.extend(os.path.join(root, name) for name in files)
    else:
        paths = [os.path.join(input_folder, name) for name in os.listdir(input_folder)]
    return sorted(p for p in paths if p.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(p))


def classify_images_with_tags(input_folder, output_folder, tags, log_text_widget, recursive, total_images, progress_callback):
    """
    Classifies images based on the provided tags and logs the results.

    Parameters:
        - input_folder (str): Path to the input folder containing images.
        - output_folder (str): Path to the output folder for classified images.
        - tags (list of str): List of tags to classify each image against.
        - log_text_widget (ScrolledText): The GUI widget to display log messages.
        - recursive (bool): Whether to search subdirectories recursively.
        - total_images (int): Total number of images to process.
        - progress_callback (function): Function to update the progress bar.
    """
    get_clip()  # Fail fast (before touching any file) if the model cannot be loaded
    processed_images = 0  # Track processed images to update the progress

    for image_path in find_images(input_folder, recursive, exclude_folder=output_folder):
        process_image(image_path, tags, log_text_widget, output_folder)
        processed_images += 1
        progress_callback(processed_images / total_images)  # Update progress


def process_image(image_path, tags, log_text_widget, output_folder):
    """
    Processes and classifies a single image, copying it into a folder corresponding
    to the predicted tag, and logging the results.

    Parameters:
        - image_path (str): The path to the image file.
        - tags (list of str): List of tags to classify the image against.
        - log_text_widget (ScrolledText): The GUI widget to display log messages.
        - output_folder (str): Path to the output folder where categorized images will be saved.
    """
    try:
        processor, model = get_clip()
        with Image.open(image_path) as image:
            inputs = processor(text=tags, images=image, return_tensors="pt", padding=True)
        with torch.inference_mode():  # No autograd graph: less memory, faster
            outputs = model(**inputs)

        # Get probabilities and convert to list for readability
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)[0].tolist()

        # Find the tag with the highest probability
        max_prob_idx = probs.index(max(probs))
        predicted_tag = tags[max_prob_idx]

        # Log each tag with its probability
        log_text_widget.insert("end", f"Image: {os.path.basename(image_path)}\n")
        for tag, prob in zip(tags, probs):
            log_text_widget.insert("end", f" - {tag}: {prob:.2%}\n")
        log_text_widget.see("end")  # Scroll to the end of log

        # Create the folder for the predicted tag if it doesn't exist
        tag_folder = os.path.join(output_folder, tag_folder_name(predicted_tag))
        os.makedirs(tag_folder, exist_ok=True)

        # Copy the original file (no re-encoding, metadata kept) into the tag's folder
        image_copy_path = unique_path(tag_folder, os.path.basename(image_path))
        shutil.copy2(image_path, image_copy_path)

    except Exception as e:
        print(e)
        log_text_widget.insert("end", f"Failed to process {os.path.basename(image_path)}: {e}\n")