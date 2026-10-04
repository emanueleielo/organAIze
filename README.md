# OrganAIze - Image Classifier

![img_1.png](img_1.png)

This project is an image classification tool that utilizes OpenAI's CLIP model to categorize images based on user-defined tags. The application features a graphical interface built with `customtkinter`, providing an intuitive experience for selecting folders, managing classification parameters, and viewing classification progress.

## Features

- **Recursive Image Search**: Optionally search for images within all subdirectories.
- **User-Defined Tags**: Enter custom tags to categorize images.
- **Progress Tracking**: Visual progress bar that updates as each image is classified.
- **Categorized Output**: Classified images are saved in folders named after their predicted tags.
- **Error Handling and Logging**: Logs each processed image with the probabilities for each tag and reports any errors.

## Prerequisites

- **Python 3.11+** (required by current `torch`, `transformers` and `pillow`)
- **Dependencies**:
  - `transformers`
  - `torch`
  - `pillow`
  - `customtkinter`

Install dependencies using:
```bash
pip install -r requirements.txt
```

## Installation

1. Clone the repository:    
    ```bash
   git clone https://github.com/emanueleielo/organAIze.git
    ```
2. Navigate to the project directory:
   ```bash
   cd organAIze
    ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
    ```

   
## Usage
![img.png](img.png)

1. Run the application:
   ```bash
   python main.py
    ```

2. In the GUI:
   - **Select Input Folder**: Choose the folder containing images to classify.
   - **Select Output Folder**: Choose where classified images should be saved.
   - **Enter Tags**: Specify comma-separated tags to categorize the images.
   - **Recursive Search**: Check this option if you want to search for images in subdirectories.
   - **Start Classification**: Click to begin. A progress bar will track the progress, and logs will display results.

3. After classification, each image is copied (unchanged, metadata included) into a folder within the output directory, named after the most likely tag. Originals are left in place, existing files are never overwritten (a name clash becomes `name_1.jpg`, `name_2.jpg`, ...), characters that are not valid in folder names (such as `/` or `:`) are replaced with `_`, and an output folder placed inside the input folder is skipped during a recursive search.

## Project Structure

- **main.py**: Entry point that starts the GUI.
- **gui.py**: Contains the `ImageClassifierApp` class, which defines the graphical interface and its logic.
- **classifier.py**: Defines the `classify_images_with_tags` function to process images based on tags and organize the output.
- **utils.py**: Loads the CLIP model and processor.
- **requirements.txt**: List of required packages.
- **tests/**: Offline tests for image discovery and sorting (the model is stubbed).

## Running the tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

## Example

1. **Input Folder**: A folder containing images to classify.
2. **Output Folder**: A directory where classified images will be saved in folders named by their predicted tags.
3. **Tags**: e.g., "dog, cat, landscape" will classify images into these categories.

## Troubleshooting

- **No images found**: Ensure the input folder contains images with extensions `.png`, `.jpg`, or `.jpeg`.
- **Model Loading Issues**: The CLIP model (about 600 MB) is downloaded from Hugging Face on the first classification run, not at startup; check your internet connection if that run fails. Later runs use the local cache.
