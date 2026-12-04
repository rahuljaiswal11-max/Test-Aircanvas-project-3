

\# SignBridge AI



An experimental hand gesture recognition application.



\## Supported Gestures



\- POSE\_OPEN

\- POSE\_FIST

\- POSE\_THUMBS\_UP



\## Technology



\- Python

\- Streamlit

\- MediaPipe

\- OpenCV

\- Scikit-learn

\- Random Forest



\## Model Architecture



\- 21 hand landmarks

\- 63 normalized features

\- Random Forest classifier



\## Run Locally



```bash

pip install -r requirements.txt

python -m streamlit run src/app.py

```



\## Project Scope



The current application classifies three experimental static hand poses.

The HELLO, STOP and GOOD text outputs are custom demonstration mappings.

This is not currently a complete Indian Sign Language translator.



