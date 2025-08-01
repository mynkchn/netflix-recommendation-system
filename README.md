# Movie Recommendation System 🎬✨

This project is a **Content-Based Movie Recommendation System** that suggests movies based on textual similarity of their descriptions using TF-IDF and Cosine Similarity.

## 📁 Project Structure

```
.
├── analysis/
│   └── lets_recommend.ipynb         # Jupyter Notebook for exploratory data analysis and model building
├── data/
│   └── mymoviedb.csv                # Dataset containing movie information
├── model/
│   ├── Cosine-Similarity.joblib     # Precomputed cosine similarity matrix
│   └── TF-IDF-Vectorizer.joblib     # Trained TF-IDF vectorizer
├── web-app/
│   └── app.py                       # Web application built with Streamlit
```

## 📌 How It Works

1. **Data Loading**  
   Load and clean the movie dataset (`mymoviedb.csv`).

2. **Feature Extraction**  
   Use **TF-IDF Vectorization** to extract meaningful features from the movie descriptions or tags.

3. **Similarity Computation**  
   Compute **Cosine Similarity** between all movie vectors.

4. **Recommendation Logic**  
   Given a movie title, return top similar movies based on cosine similarity.

5. **Web App Interface**  
   A simple web interface (`app.py`) allows users to input a movie title and get recommendations.

## 🚀 Getting Started

1. Clone the repo:
   ```bash
   git clone https://github.com/your-username/movie-recommender.git
   cd movie-recommender
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   cd web-app
   streamlit run app.py  # or python app.py if using Flask
   ```

## 📦 Requirements

- Python 3.x
- pandas
- scikit-learn
- joblib
- matplotlib
- seaborn
- scipy
- numpy
- streamlit or flask (depending on your app framework)

## 🧠 Model Files

- `TF-IDF-Vectorizer.joblib`: Used to convert movie descriptions into numerical form.
- `Cosine-Similarity.joblib`: Used to find similar movies efficiently.
