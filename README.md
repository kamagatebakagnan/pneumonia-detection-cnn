# Pneumonia Detection CNN

Détection automatique de pneumonie sur radiographies pulmonaires.
Dataset : [Chest X-Ray Images](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(5 263 radiographies · 2 classes : NORMAL / PNEUMONIA)

## Problématique
Détecter automatiquement la pneumonie sur des radiographies pour
assister les radiologues — réduire les délais de diagnostic et
les cas non détectés.

## Pipeline
```
Images brutes → Preprocessing → CNN Scratch → ResNet50 → Grad-CAM
```

## Résultats

| Modèle | AUC-ROC | F1-macro | FN (pneumonies ratées) |
|--------|---------|----------|------------------------|
| CNN from Scratch | 0.9901 | 0.8837 | 123 |
| ResNet50 Phase 1 | 0.9838 | — | — |
| **ResNet50 Phase 2** | **0.9983** | **0.9768** | **14** |

Réduction des Faux Négatifs : **-88.6%** grâce au Transfer Learning

## Choix techniques
- Data Augmentation : flip, rotation, ColorJitter
- WeightedRandomSampler : compensation du déséquilibre (1:2.9)
- Transfer Learning ResNet50 en 2 phases :
  - Phase 1 : classifier seul (5 epochs, lr=1e-3)
  - Phase 2 : layer4 + classifier (10 epochs, lr=1e-4)
- Seuil optimal : ajustable pour cibler Recall >= 0.95
- Grad-CAM : validation médicale des zones d'attention

## Grad-CAM — Validation médicale
Les heatmaps confirment que ResNet50 regarde les bonnes zones :
- NORMAL : structures normales (diaphragme, médiastin)
- PNEUMONIA : zones d'infiltrats pulmonaires

## Structure
```
pneumonia-detection-cnn/
├── notebooks/
│   └── pneumonia-detection-cnn.ipynb
├── .gitignore
├── LICENSE
└── README.md
```

## Installation
```bash
git clone https://github.com/kamagatebakagnan/pneumonia-detection-cnn.git
cd pneumonia-detection-cnn
pip install torch torchvision Pillow scikit-learn matplotlib seaborn opencv-python
jupyter notebook notebooks/pneumonia-detection-cnn.ipynb
```
```

Commit :
```
docs: README complet avec résultats et Grad-CAM
