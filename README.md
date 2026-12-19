# MeowMind

A free, browser-based two-way cat communication companion.

## Current capabilities

- Record or upload cat vocalisations.
- Measure basic acoustic features (duration, RMS energy, zero-crossing rate, spectral centroid and approximate pitch).
- Add context and body-language observations.
- Save and export a cat communication journal.
- Record and replay voice cues in the owner's own voice.
- Export saved voice cues individually.

## Important scientific boundary

MeowMind does **not** claim to translate cat vocalisations into exact sentences. The current version reports measurable audio characteristics and provides context prompts. It does not diagnose pain, illness, fear or stress.

The public CatMeows dataset contains 440 recordings from 21 cats, gathered in three eliciting contexts: brushing, isolation in an unfamiliar environment, and waiting for food. Those are experimental contexts, not a complete cat-language vocabulary.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Project flow

```mermaid
flowchart TD
    A[MeowMind Web App] --> B[Cat to Human]
    A --> C[Human to Cat]
    B --> D[Record or upload cat audio]
    D --> E[Acoustic feature extraction]
    E --> F[Context and body-language notes]
    F --> G[Observation journal and CSV export]
    C --> H[Record owner's actual voice]
    H --> I[Save and replay consistent cues]
    I --> J[Reward-based association and practice]
```

## Research source

- CatMeows: https://zenodo.org/records/4008297
- Prepared Hugging Face mirror: https://huggingface.co/datasets/oliveirabruno01/openfarm-catmeows

Check the original dataset's current terms and attribution requirements before redistribution or commercial use. The Zenodo record describes use for scientific research and non-commercial purposes; do not assume it can be repackaged for commercial use.

## Free hosting

The app can be deployed on Streamlit Community Cloud using a GitHub repository. Free hosting has resource, uptime and storage limitations. The app currently writes journal and voice files to local app storage; hosted local storage may be ephemeral. A durable public product will need a persistent storage layer with a genuinely free tier, and the deployment owner must review its limits and privacy terms.
