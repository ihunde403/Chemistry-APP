# Chemistry Calc

Chemistry Calc is a mobile-friendly A-level inorganic chemistry learning app built
with Python, Streamlit and SQLite. Its main reference scope is modern groups 1, 2,
4, 6 and 7, with the full period 3 included for across-period comparisons.
Modern groups 4, 6 and 7 are transition-metal groups, so the selected scope includes
transition elements. Fluorine, chlorine, bromine and iodine are also included
for the group 1–halogen reaction library.

The app has seven sections: Home, Balance, Elements, Reactions, AI Tutor, Notes
and Profile.
The equation balancer conserves atoms and ionic charge. The reactant-based
predictor matches user input against curated reaction records, ignoring reactant
order, coefficients and phase labels. It displays the recorded products and
conditions; it does not infer products for unsupported reactant sets. The Notes
section includes expanded, original explanations with links to open references.
The reaction library includes cited lithium, sodium and potassium examples with
fluorine, chlorine, bromine and iodine.

## GPT Tutor setup

The optional AI Tutor uses the OpenAI API and the curated notes/reactions as
context. Configure an API key outside the source code:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
streamlit run app.py
```

For Streamlit hosting, add `OPENAI_API_KEY` through the platform's secrets
settings. Do not commit keys to the repository. Questions and app reference data
are sent to OpenAI when a question is submitted, and API usage may be billed.

The suggested links to *Demystifying Inorganic Chemistry* (Scribd), E. N.
Ramsden's *A-Level Chemistry* (4th edition), and *Chemistry in Context* (6th
edition, Graham C. Hill and John S. Holman) are for further reading only.
Textbook passages are not imported into the app; explanations are original and
cite the open references shown with each note.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The SQLite database is initialized from `data/seed_data.json` on startup.
Reaction, element and note records link to source entries in the same seed file.
The supplied laboratory and molecular images are used for section backgrounds; a
separate chemistry image provides the consistent header banner.

## Test

```powershell
python -m unittest discover -s tests -v
```

Equation history, saved equations, favorite elements and bookmarked notes are
session-only in this first release. The app is a learning reference, not a
laboratory procedure or safety guide.
