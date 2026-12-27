# Streamlit deployment note

The dashboard is ready to run locally after installing `requirements.txt`, because the complete local bundle includes `processed/` and `models/` artifacts.

The GitHub `.gitignore` intentionally excludes the original MovieLens ZIP, sampled ratings, catalogue cache, TF-IDF matrix, trained collaborative assets and reports. Therefore, a fresh Streamlit Community Cloud deploy from the source-only GitHub repository will not have the assets required by `dashboard/app.py`.

Before deploying to Streamlit Community Cloud, build a separate compact deployment asset bundle (catalogue fields needed by the UI, sampled training history, popularity table, sparse TF-IDF matrix, vectorizer and fitted model factors) and include it in the app repository, subject to GroupLens dataset conditions and GitHub file-size limits. Do not upload the full 32M archive as a workaround.

Local run:

```powershell
python -m streamlit run dashboard/app.py
```

Cloud deployment should be treated as a follow-on after local verification.
