# Wildlife species classification: small CNN vs transfer learning

A TensorFlow/Keras comparison of custom CNNs, data augmentation and three ImageNet backbones (VGG16, ResNet50, MobileNetV2) for telling birds, deer and horses apart in low-resolution CIFAR-10 images.

![Python](https://img.shields.io/badge/Python-3.10-2a78d6?style=flat-square&labelColor=3d444d) ![Licence](https://img.shields.io/badge/Licence-MIT-2a78d6?style=flat-square&labelColor=3d444d) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chiwama-MM/wildlife-species-classification/blob/main/wildlife_classification.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/model-comparison-dark.png">
  <img alt="Test accuracy by model: tuned deep CNN with RMSprop 84.0%, baseline CNN 82.3%, CNN with augmentation 79.3%, VGG16 transfer 77.3%, ResNet50 transfer 77.3%, MobileNetV2 transfer 56.9%, against a chance level of 33.3%" src="docs/images/model-comparison-light.png" width="100%">
</picture>

## Why

Camera traps produce far more images than people can label, and conservation teams often work with small, low-quality images and limited compute. The usual advice is to add data augmentation and start from a pretrained ImageNet model. I wanted to test that advice in a deliberately hard setting: three similar animal classes at 32x32 pixels.

## Approach

1. **Data.** Filter CIFAR-10 to bird, deer and horse: 15,000 training images (5,000 per class) and 3,000 test images. Scale pixels to [0, 1], shuffle with a fixed seed and hold out 20% for validation (12,000 / 3,000).
2. **Five models.** A three-block baseline CNN (356k parameters); a CNN with batch normalisation and an augmentation layer (flip, rotation, zoom, contrast, brightness); and frozen VGG16, ResNet50 and MobileNetV2 backbones, each with its own `preprocess_input` step and a small dense head.
3. **Training.** Adam (lr 0.001), batch size 32, up to 30 epochs, early stopping (patience 10) and learning-rate reduction on plateau.
4. **Tuning.** Deeper, low-dropout, wider and residual CNN variants, then Adam, SGD with momentum and RMSprop on the deep variant.
5. **Evaluation.** Test accuracy, per-class precision, recall and F1, and confusion matrices.

## Results

| Model | Test accuracy | Recall: bird / deer / horse | Parameters (trainable) |
|---|---|---|---|
| **Deep CNN + RMSprop (tuned)** | **84.0%** | 75.0% / 84.3% / 92.7% | 847k (846k) |
| Baseline CNN | 82.3% | 78.8% / 79.1% / 88.9% | 356k (356k) |
| CNN + augmentation | 79.3% | 74.7% / 68.7% / 94.5% | 619k (619k) |
| VGG16 transfer | 77.3% | 76.4% / 68.4% / 87.1% | 14.8M (132k) |
| ResNet50 transfer | 77.3% | 75.0% / 68.3% / 88.6% | 24.1M (525k) |
| MobileNetV2 transfer | 56.9% | 34.7% / 51.1% / 84.9% | 2.6M (329k) |

The best model was the deeper CNN trained with RMSprop, at 84.0%. Adam at the same learning rate came close (83.4%). Dropping Adam's learning rate to 0.0001 gave 70.7% within the 30-epoch budget, and SGD with momentum gave 75.4%. Horses were the easiest class for the best model (92.7% correct) and birds the hardest (75.0%). The most common mistake was a bird labelled as a deer, which happened 144 times.

Three things stand out:

- **At 32x32 pixels, frozen ImageNet backbones lose to small CNNs trained from scratch.** VGG16 and ResNet50 both reached 77.3%, five points behind the baseline. MobileNetV2 reached only 56.9%, and its validation accuracy stayed between 52% and 56% from the first epoch to the last. It labelled many images as horses.
- **Augmentation didn't help here.** In the main comparison the augmented CNN scored three points below the baseline. In the tuning run the same architecture scored 81.9%, level with the baseline. Augmentation may need more than 30 epochs to pay off. Within that budget it didn't.
- **Single runs vary by a couple of points.** The augmented CNN's two runs differed by 2.6 points, so gaps that small are within run-to-run noise. The gaps to MobileNetV2 and to the low-learning-rate run are much larger than that and are real.

## How it works

```mermaid
flowchart LR
    A[CIFAR-10] --> B[Bird / deer / horse]
    B --> C[Scale, shuffle, split]
    C --> D[Baseline and tuned CNNs]
    C --> E[Augmentation layer]
    E --> F[CNN + aug]
    C --> P[preprocess_input]
    P --> G[VGG16 / ResNet50 / MobileNetV2]
    D --> H[Test evaluation]
    F --> H
    G --> H
```

## Run it

The quickest way is the **Open in Colab** badge above. Choose *Runtime → Change runtime type → GPU*, then run all cells. CIFAR-10 downloads automatically through `keras.datasets`.

To run it locally (tested with Python 3.10 and TensorFlow 2.15 on CPU):

```bash
git clone https://github.com/Chiwama-MM/wildlife-species-classification.git
cd wildlife-species-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook wildlife_classification.ipynb
```

The notebook trains 15 models. On a laptop CPU (Ryzen AI 9, 32 GB RAM) the full run took about 90 minutes.

## Limitations and next steps

- **Give transfer learning a fair test.** Upscaling inputs to 96 to 224 pixels and fine-tuning the top layers of each backbone should close the gap with the CNNs, and it might reverse it.
- **Repeat runs.** Training each model with three to five seeds and reporting the mean and spread would show which differences are real.
- **CIFAR-10 is not camera-trap data.** Real deployments need higher-resolution images, night shots and partial views, for example from Snapshot Serengeti.

## Data & credits

- Krizhevsky, A. (2009). [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/cifar.html) (CIFAR-10).
- Pretrained ImageNet weights for VGG16, ResNet50 and MobileNetV2 come from `tensorflow.keras.applications`.
- Some CNN layer blocks closely match public examples flagged by GitHub Copilot's code-referencing check; see [CITATIONS.md](CITATIONS.md).

## Licence

Released under the [MIT Licence](LICENSE).
