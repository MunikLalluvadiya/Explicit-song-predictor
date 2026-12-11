Live Demo : https://muniklalluvadiya-explicit-song-predictor-app-opjtkf.streamlit.app/

# Explicit Song Predictor

A machine learning project that predicts whether a Spotify song is **explicit** (has adult or abusive lyrics) or not, using only the song's audio features.

## Dataset

- Spotify Tracks Dataset (about 114,000 songs, 114 genres)
- After removing duplicate songs, about 89,700 songs were left
- Only about 8% of the songs are explicit, so the data is imbalanced

## What I did

1. Removed duplicate songs
2. Dropped columns that are not useful (track id, track name, album name, artists, key, mode, time signature)
3. Converted the genre column into numbers (one-hot encoding)
4. Split the data into 80% train and 20% test
5. Trained 7 different models and compared them
6. Tuned the best model (Random Forest)
7. Saved the final model

## Results

Accuracy is not a good measure here, because a model that says "not explicit" for every song would still be 92% correct. So I used the **F1 score of the explicit class**.

| Model                  | F1 score |
|------------------------|----------|
| Random Forest (tuned)  | 0.57     |
| Random Forest          | 0.47     |
| KNN                    | 0.47     |
| XGBoost                | 0.46     |
| Decision Tree          | 0.44     |
| Logistic Regression    | 0.23     |
| ANN                    | 0.20     |
| Naive Bayes            | 0.00     |

Final model: Random Forest, with a PR-AUC of 0.62 (random guessing would give about 0.08).

## What I found

- `speechiness` (how many spoken words are in a song) is the most important feature
- Audio features alone can only predict explicit songs up to a point, because explicit is about the lyrics and audio does not capture lyrics
- My first results were wrong because I accidentally converted all decimal columns to integers. After fixing it, every model improved

## Try it yourself

**Live app:** add your Streamlit link here

Or run it on your computer:

1. Install the libraries: `pip install streamlit pandas scikit-learn joblib`
2. Run: `streamlit run app.py`
3. Keep the default values or change them, then click Predict

It shows the probability of the song being explicit and the final answer.

## Files

- `data/` : the dataset
- `notebooks/` : EDA, cleaning and all the model notebooks
- `models/` : the saved model
- `app.py` : Streamlit app
- `Model_Testing.py` : script to test the model on one song