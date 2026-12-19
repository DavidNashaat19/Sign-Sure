# SignSure: Offline Signature Verification

**Is this signature genuine or forged?** SignSure checks a handwritten signature against a person's reference signatures and gives a verdict in about 60 ms. Choose from eleven verification models, from hand-crafted texture features to Vision Transformers, and check signatures from an upload, a drawing or a live webcam.

![Python](https://img.shields.io/badge/python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20ready-orange) ![Gradio](https://img.shields.io/badge/UI-Gradio%205-green) ![Dataset](https://img.shields.io/badge/trained%20on-CEDAR-lightgrey)

---

## Features

- **Eleven models in one app.** Switch models from a dropdown. Each one shows a card explaining how it works and how accurate it is.
- **Best model: 11.1% equal error rate** on writers it never saw in training.
- **Real time on a CPU.** About 59 ms per verification (95th percentile 73 ms), and 0.5 s to enrol a new person.
- **Many ways to check a signature.** Upload, paste, phone photo, draw it on screen, or hold it up to the webcam.
- **Your own signatures.** Enrol yourself with 3 to 12 photos of your real signature.
- **Built-in examples.** Five demo writers with genuine and skilled-forgery samples, ready to try.
- **Adjustable strictness.** A slider moves the accept threshold.

## Quick start

### Windows

Double-click **`run_app.bat`**. The first run installs the packages, so it needs internet once. The browser then opens by itself at `http://127.0.0.1:7860`.

### Any OS

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python signature_app.py
```

Developed with Python 3.13. The saved SVMs were made with scikit-learn 1.6.1; a newer version prints a version-mismatch warning, so install `scikit-learn==1.6.1` if you see one. Set the `PORT` environment variable to use a port other than 7860.


## Using the app

1. **Pick a model.** The best one is selected by default.
2. **Pick a person.** Use one of the 5 demo writers, or open *…or use my own signatures* and upload 3 to 12 photos of your real signature.
3. **Check a signature.** Upload, paste or take a picture, tick *this is a phone / camera photo* if it is one, or press *Try a genuine / forged example*. The verdict shows the score, the threshold and the time it took, next to the cleaned image the model sees.
4. **Draw it instead.** Open *Draw it instead*, sign with the mouse or a pen, and press *Check my drawing*.
5. **Live camera.** Open *Live camera* and hold a signature on white paper in front of the webcam. The app scores a frame every 0.5 s and shows the average of the latest frames.

**Tip:** for a reliable demo, use the built-in examples. The models learned from scanned signatures, so phone photos and drawings give less accurate results.

## Models

Equal error rate (EER) over 11 folds of writers the model never trained on. Lower is better. FAR = forgeries accepted, FRR = genuine signatures rejected.

| Model | Approach | EER (%) | FAR (%) | FRR (%) |
|---|---|---:|---:|---:|
| **ResNet18 fine-tuned + per-person SVM** (default) | Pretrained CNN | **11.1 ± 5.5** | 11.2 | 10.9 |
| ResNet50 embeddings + pair SVM | Pretrained CNN | 16.7 ± 4.8 | 17.3 | 17.6 |
| 5-block CNN + per-person SVM | CNN from scratch | 18.1 ± 8.0 | 17.3 | 17.6 |
| ViT-B/16 + co-tuplet-style loss | Pretrained transformer | 19.2 ± 7.7 | 20.2 | 20.3 |
| Frozen ViT-B/16 + one-class SVM | Pretrained transformer | 23.3 ± 5.4 | 25.4 | 25.3 |
| Multiscale CNN + co-tuplet-style loss | CNN from scratch | 23.8 ± 7.6 | 24.9 | 26.7 |
| Siamese ResNet18, contrastive loss | Pretrained Siamese | 24.0 ± 9.3 | 25.1 | 25.5 |
| HOG + LBP features + pair SVM | Hand-crafted features | 27.9 ± 5.9 | 30.4 | 30.5 |
| Siamese CNN, contrastive loss | Siamese from scratch | 32.1 ± 7.9 | 34.3 | 33.5 |
| HOG + LBP features + pair kNN | Hand-crafted features | 37.8 ± 4.9 | 40.5 | 40.5 |
| Convolutional autoencoder | One-class, genuine only | 39.0 ± 5.8 | 40.2 | 39.1 |

Per-fold numbers are in [`cv_stats.json`](cv_stats.json); each model's description is in [`model_info.json`](model_info.json).

**How the default model works.** A ResNet18, fine-tuned to tell writers apart, turns each signature into a 512-number description. When you enrol a person, an SVM learns their references against genuine signatures and skilled forgeries of other writers. A signature is accepted when its SVM score reaches the threshold.

## How a signature is processed

1. **Grayscale.** Phone photos also get a lighting fix that divides out paper shadows.
2. **Otsu binarization.** The ink becomes black, the paper white.
3. **Crop to the ink**, then resize and pad to 128 × 256 px.
4. **Score** against the person's enrolled references with the chosen model.

The same cleaning was applied to every training image. Binarizing also removes a known shortcut in the CEDAR dataset, where genuine scans have darker backgrounds than forged ones.

## Using the models in code

```python
import zoo
from sigcore import preprocess, to_gray

found = zoo.discover(".")                         # every model folder, with its tuned threshold
mid = "m2_pretrained_resnet18_ft_svm_hardneg_v2"  # the default model
model = zoo.Zoo(found[mid]["folder"], found[mid]["card"])

refs = [preprocess(to_gray(p)) for p in ["ref1.png", "ref2.png", "ref3.png"]]
profile = model.enroll(refs)

score = model.score(profile, [preprocess(to_gray("questioned.png"))])[0]
print("genuine" if score >= model.threshold else "forged", round(score, 3))
```

Use `to_gray(path, camera=True)` for phone photos. `zoo.discover(".")` lists every model id the app can load.

## Project structure

```
├── signature_app.py      # the Gradio app
├── sigcore.py            # image cleaning + the default model's pipeline
├── zoo.py                # loads any of the 11 models behind one interface
├── bank.npz              # its reference features (SVM negatives)
├── config.json           # its settings, test results and latency
├── models/<model_id>/    # card.json + weights for the other 10 models
├── cv_stats.json         # accuracy and thresholds for every model
├── model_info.json       # model descriptions shown in the app
├── demo_samples/w1–w5/   # references, genuine and forged examples of 5 demo writers
├── requirements.txt
└── run_app.bat           # Windows one-click launcher
```

## Limitations

- **Trained on scans only.** Every model learned from CEDAR scans. Phone photos and drawings look different, so expect lower accuracy on them.
- **Accuracy varies by person.** Even the default model ranges from 3.3% to 18.3% EER depending on which writers it is tested on.
- **Research tool, not a security product.** Do not use it to authorize real documents.

## Acknowledgements

The models follow ideas from these papers:

1. Pal, S., Alaei, A., Pal, U., Blumenstein, M. *Performance of an off-line signature verification method based on texture features on a large Indic-script signature dataset.* DAS 2016.
2. Hafemann, L. G., Sabourin, R., Oliveira, L. S. *Learning features for offline handwritten signature verification using deep convolutional neural networks.* arXiv:1705.05787, 2017.
3. Dey, S., Dutta, A., Toledo, J. I., Ghosh, S. K., Lladós, J., Pal, U. *SigNet: convolutional Siamese network for writer independent offline signature verification.* arXiv:1707.02131, 2017.
4. Huang, F.-H., Lu, H.-M. *Multiscale feature learning using co-tuplet loss for offline handwritten signature verification.* arXiv:2308.00428, 2024.
5. Li, H., Wei, P., Ma, Z., Li, C., Zheng, N. *TransOSV: offline signature verification with transformers.* Pattern Recognition 145, 2024.

## Dataset and license

The signature images come from the CEDAR dataset (Center of Excellence for Document Analysis and Recognition, University at Buffalo). They belong to their owners and are included only as demo examples for research and teaching. Get the full dataset from its official source.

Code: [choose a license, e.g. MIT].
