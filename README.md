# ARCADE: Coronary Artery Segmentation in X-ray Angiography

This project finds the coronary (heart) arteries in X-ray angiography images. A deep learning model reads a grey X-ray image and marks every pixel that belongs to an artery. Finding the arteries is the first step in measuring a narrowed or blocked section, and outlining them by hand is slow.

On 300 unseen test images, the model reached a **Dice score of 0.80** and an **IoU of 0.66**.

![Two X-ray images, each shown before enhancement, after enhancement, as the model's output, and compared with the expert labels](images/example.png)

*Two validation images. Top: a good result (Dice 0.87). Bottom: a harder one (Dice 0.61), where the model missed two thin branches and marked a visible artery that the experts had not labelled. These outputs come from a separate training run saved in January 2026.*

## Results

Measured on the 300 test images of the [ARCADE dataset](https://doi.org/10.5281/zenodo.10390295), which the model never saw during training.

| Metric | Score | Meaning |
|---|---|---|
| Dice (same as F1) | 0.796 | Overlap between the model's mask and the experts' mask |
| IoU | 0.664 | A stricter measure of the same overlap |
| Precision | 0.835 | Of the pixels marked as artery, the share that is correct |
| Recall | 0.763 | Of the true artery pixels, the share that was found |
| Specificity | 0.994 | Of the background pixels, the share left unmarked |
| Accuracy | 0.986 | Share of all pixels that are correct. Less useful here, because about 96% of each image is background |

The best Dice score on the 200 validation images was 0.83.

## How it works

1. **Enhance the image.** Six OpenCV steps, including background removal, CLAHE, top-hat filtering and a bilateral filter, raise the contrast of thin arteries.
2. **Vary the training images.** Random flips, rotations, distortions, noise, blur and cut-outs (Albumentations) help the model cope with new images.
3. **Find the arteries.** A ResUNet++-style network with 57.9 million parameters combines residual blocks, squeeze-and-excitation, atrous spatial pyramid pooling (ASPP) and attention gates.
4. **Train from scratch.** A mix of Dice, centreline and focal losses, the AdamW optimizer, and a learning rate that warms up and then falls along a cosine curve, for up to 100 epochs.
5. **Clean up the result.** The model predicts on each image and on three flipped copies of it. The four predictions are averaged, and small specks are removed.

![Network diagram: four encoder levels, a bridge with ASPP, four decoder levels with attention gates, and three extra outputs used only in training](images/architecture.png)

## Run it

You need Python 3.9 or newer, and an NVIDIA GPU to train in a reasonable time. We used an RTX 6000 Ada.

1. Get the code and install the libraries:

   ```bash
   git clone https://github.com/jalawadiakshay-gif/ARCADE.git
   cd ARCADE
   pip install -r requirements.txt
   ```

   On Windows, this installs PyTorch without GPU support. Install the GPU version from [pytorch.org](https://pytorch.org/get-started/locally/) first.

2. Download the [ARCADE dataset](https://doi.org/10.5281/zenodo.10390295) and unzip it. This project uses the `syntax` folder:

   ```
   arcade/syntax/
     train/   images/   annotations/train.json   (1,000 images)
     val/     images/   annotations/val.json     (200 images)
     test/    images/   annotations/test.json    (300 images)
   ```

3. Near the top of `ARCADE.py`, set `BASE_DIR` to your `arcade/syntax` folder and `SAVE_DIR` to the folder where the trained model should be saved.

4. Train and test:

   ```bash
   python ARCADE.py
   ```

   The script keeps the model with the best validation Dice, then prints its scores on the test images. Your scores can differ from ours, because the random changes to the training images are different in every run.

The trained model is not included, because the file is larger than GitHub allows.

## Limitations

- **Thin branches are often missed.** This is why recall (0.76) is lower than precision (0.83).
- **The labels are not complete.** The dataset's authors say only about 60 to 80% of the vessel area is labelled, so a real artery without a label counts as an error.
- **One dataset only.** All images come from one heart institute, so results on images from other hospitals are not known.
- **Not for medical use.** The model outlines arteries. It does not diagnose disease.
- **No test of each part.** We did not measure how much each step, such as the image enhancement, adds to the final score.
- **One loss term has no effect.** The boundary term in the loss always works out to zero, so the Dice, centreline and focal terms do all the work.

The team also tried to detect stenosis (narrowed arteries) with YOLOv8. Those results are at an early stage, and that code is not in this repository.

## Team

Mini project at the School of Computer Science and Engineering, KLE Technological University, Hubballi, guided by Dr. Nirmala S R.

| Member | Main work |
|---|---|
| Akshay Jalawadi | Segmentation model: training, evaluation and visualisation |
| Bhagya Dasma | Segmentation: image enhancement and performance tuning |
| S Ganavi | Stenosis: confidence scoring, severity estimation and evaluation |
| Arudha Goudar | Stenosis: YOLOv8 training, synthetic images and visualisation |

## References

- Dataset: M. Popov et al., [Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images](https://doi.org/10.1038/s41597-023-02871-z), *Scientific Data* 11, 20 (2024). Released under CC0.
- Network: D. Jha et al., [ResUNet++: An Advanced Architecture for Medical Image Segmentation](https://arxiv.org/abs/1911.07067) (2019). Ours follows the same idea but differs in some layers.
