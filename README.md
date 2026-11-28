# Chest X-Ray Diagnosis Server (DenseNet121)

A Flask server around a trained **DenseNet121** multi-label model that detects **14 chest pathologies** in an uploaded X-ray. It checks image quality first, so it won't give a diagnosis for a blank, blurry or non-X-ray image.

**Related:** [NeuroXray: CNN vs RNN comparison](https://github.com/Sakshamebdev873/rnn-and-cnn-model-chest-xray)

## Detected conditions

Atelectasis · Cardiomegaly · Effusion · Infiltration · Mass · Nodule · Pneumonia · Pneumothorax · Consolidation · Edema · Emphysema · Fibrosis · Pleural Thickening · Hernia

## How it works

1. The image is resized to 224×224 RGB.
2. A **quality check** rejects images that are:
   - blank or lacking detail (low standard deviation)
   - too dark or too bright
   - **colour photos** (an X-ray is greyscale, so the RGB channels should match)
   - too blurry (low variance in pixel gradients)
3. DenseNet preprocessing → model → per-class probabilities, with a 0.5 threshold.
4. A built-in web page lets you upload an image and see the results.

## Run it

```bash
pip install -r requirements.txt     # flask, tensorflow, pillow, numpy
python server.py
```

Open http://localhost:5000. The model file `chest_xray_densenet.keras` must be next to `server.py`.

> For educational and research use only. This is not a medical device.
