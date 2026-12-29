# Code citations

GitHub Copilot's code-referencing check flagged parts of the model definitions in `wildlife_classification.ipynb` as closely matching code in the public repositories below. The matches are standard Keras CNN building blocks (`Conv2D` → `BatchNormalization` → `MaxPooling2D` stacks, followed by `Flatten` → `Dense` → `Dropout`), which are common across CIFAR-10 examples. They are listed here for transparency.

| Repository and file | Licence reported | Matched block |
|---|---|---|
| [omarubaid/cifar10-convnet: `CV2nd.py`](https://github.com/omarubaid/cifar10-convnet/blob/2024e680a3489edba964709c5bc74729438555aa/CV2nd.py) | MIT | Baseline CNN: 32/64/128-filter `Conv2D` + `MaxPooling2D`, `Dense(128)`, `Dropout(0.5)` |
| [rajgupta5/Tensorflow-Specialization: `7.device_placement.py`](https://github.com/rajgupta5/Tensorflow-Specialization/blob/2b08f47ea8c24e9645b5f00e9162064851d6499c/coursera-imperial-college-london/customizing_your_models_with_tensorflow2/week1/7.device_placement.py) | Unknown | Baseline CNN, same block as above |
| [RossMunn/GazeEstimation: `main.py`](https://github.com/RossMunn/GazeEstimation/blob/5b7d4b611e7581b361090210545284e1486eea11/main.py) | Unknown | Augmented CNN: `Conv2D` + `BatchNormalization` + `MaxPooling2D` blocks, `Dense(256)`, `Dropout(0.5)` |
| [Crystal14w/CNN-ImagePredictor-CIFAR10: `Image_Analyzer.py`](https://github.com/Crystal14w/CNN-ImagePredictor-CIFAR10/blob/a6e1d2db1ff4f6c754287e3c4d532f476a13a3ba/Image_Analyzer.py) | Unknown | Deeper CNN variants: paired `Conv2D` + `BatchNormalization` layers with `Dropout(0.2)` / `Dropout(0.3)` |
| [DityaChawla/intelunnati_Ditya: `MNIST.py`](https://github.com/DityaChawla/intelunnati_Ditya/blob/0093b7fe07e3382a439982d13c2e69ab87ab9999/Ditya_MIT_MNIST-Fashion/Codes/MNIST.py) | Unknown | Deeper CNN variants, same block as above |
| [hammad679/Age-and-Gender-Detection-Using-CNN-and-OpenCV: `faceandagedetection.py`](https://github.com/hammad679/Age-and-Gender-Detection-Using-CNN-and-OpenCV/blob/f49e386ac24aa37f68937547900e7818be9b8b1a/faceandagedetection.py) | Unknown | Deeper CNN variants, same block as above |

The original Copilot export repeated each match several times (32 entries for these 6 files). It has been condensed to one row per file.
