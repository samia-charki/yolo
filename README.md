Détection de Fruits et Légumes + Calories

📂 Structure du Repository

yolo/
├── weights/
│   ├── best.pt          
│   └── yolov8l.pt       # Modèle COCO pré-entraîné
├── inference.py         # Script d’inference
├── requirements.txt     # Packages nécessaires
└── README.md            # Ce fichier d’instructions


---

⚙ Installation

1. Cloner le repository :

``bash
git clone 
https://github.com/samia-charki/yolo.git
cd yolo


2. Créer un environnement virtuel (optionnel mais recommandé) :



python -m venv venv
source venv/bin/activate      # Linux / Mac
venv\Scripts\activate         # Windows

3. Installer les packages requis :



pip install -r requirements.txt

---
🖼 Utilisation

1. Vérifiez que les fichiers suivants existent dans le dossier weights/ :



weights/best.pt
weights/yolov8l.pt

2. Lancer le script d’inference :



python inference.py

Cela ouvrira la caméra et affichera les détections + calories.

Appuyez sur q pour fermer la fenêtre.




---
📝 Chemins dans inference.py

Dans le code, utilisez des chemins relatifs au repository :

coco_model = YOLO("weights/yolov8l.pt")
custom_model = YOLO("weights/best.pt")

📥 Téléchargement des Poids

Les poids du modèle sont disponibles en téléchargement via les liens suivants :

Modèle personnalisé fine-tuné (best.pt) :
Télécharger 
- [best.pt](https://drive.google.com/file/d/1l-in13c0B0ZOhlZ_-_v6tlwgfM4hvqmz/view?usp=sharing)



Modèle COCO pré-entraîné (yolov8l.pt) :
Télécharger 
- [yolov8l.pt](https://drive.google.com/file/d/1Aj2Fu1_QpbjTg7CB1BvIMfL_pZJKBGYD/view?usp=sharing)


> ⚠ Les fichiers .pt sont volumineux. Veuillez les télécharger et les placer dans le dossier weights/ avant d'exécuter le script inference.py.