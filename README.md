## NYC Taxi Latent Explorer

This is a Streamlit app for exploring NYC yellow taxi trip data with an autoencoder.

The app fetches up to 10,000 rows from NYC Open Data, applies preprocessing, trains a neural autoencoder, and projects trips into a 2D latent space so you can inspect clusters and patterns.

Main things you can do:
- Fetch and preprocess taxi trips.
- Choose numeric features and train the model.
- Visualize trips in latent 2D with hover details.
- Filter trips in the sidebar to inspect subsets.

Run locally:

```bash
streamlit run app.py
```
