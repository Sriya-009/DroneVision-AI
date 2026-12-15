# DroneVision AI — Full-frame annotated video build

## Key fix
The object-detection MP4 now runs inference on EVERY source frame and preserves the original video's FPS and resolution. It contains the video image with YOLO bounding boxes, class labels, confidence scores and available ByteTrack IDs.

The separate environmental segmentation MP4 is sampled at the selected segmentation FPS to keep processing manageable. The downloaded MP4 does not include the Streamlit webpage/sidebar/dashboard UI.

## Install and run (PowerShell)
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
If `.venv` already exists, activate it and install updated requirements. Python 3.14 may not have compatible PyTorch wheels on every Windows setup; if installation fails, use Python 3.11 or 3.12.

## Limitations
The default YOLO model recognizes only its trained general-object classes. The default SegFormer model is a general-scene ADE20K model, not drone-specialized. Fine-tune YOLO with VisDrone/DOTA and SegFormer with LoveDA for robust aerial recognition. Environmental percentages are image-pixel estimates, not surveyed ground area. Track IDs can switch after occlusion.
