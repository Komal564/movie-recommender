# Movie Review & Recommendation System (BCA project)
import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_URL = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
REVIEW_FILE = "reviews.csv"
COLUMNS = ["movie_id", "title", "user", "stars", "review", "sentiment"]

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_data  # so the CSV is downloaded only once, not on every click
def load_data():
    df = pd.read_csv(DATA_URL)
    # TF-IDF cannot read NaN, so empty text is filled with ""
    for col in ["genres", "keywords", "cast", "director", "overview", "release_date"]:
        df[col] = df[col].fillna("")
    # join two-word genres so they are not split into two words later
    df["genre_list"] = (df["genres"].str.replace("Science Fiction", "Science-Fiction")
                        .str.replace("TV Movie", "TV-Movie").str.split())
    # one text column describing each movie
    df["tags"] = df["genres"] + " " + df["keywords"] + " " + df["cast"] + " " + df["director"]
    return df.reset_index(drop=True)


@st.cache_resource
def make_vectors(tags):
    # TF-IDF gives rare words more weight than very common words
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    return tfidf.fit_transform(tags)


def recommend(index, vectors, n=5):
    # compare only the chosen movie with all others (saves memory)
    scores = cosine_similarity(vectors[index], vectors).flatten()
    order = scores.argsort()[::-1]
    # remove the chosen movie itself and movies with nothing in common
    return [(i, scores[i]) for i in order if i != index and scores[i] > 0][:n]


def get_sentiment(stars):
    if stars >= 4:
        return "Positive"
    if stars == 3:
        return "Neutral"
    return "Negative"


def load_reviews():
    try:
        return pd.read_csv(REVIEW_FILE)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=COLUMNS)


def bar_chart(values, labels, title, xlabel):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    sns.barplot(x=list(values), y=list(labels), color="#4C72B0", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)  # free memory


try:
    movies = load_data()
except Exception as error:
    st.error(f"Could not load the dataset. Check your internet connection. ({error})")
    st.stop()

vectors = make_vectors(movies["tags"])


def movie_name(i):
    # year is shown because some movies have the same title
    return f"{movies.at[i, 'title']} ({movies.at[i, 'release_date'][:4]})"


def surprise_me():
    # pick a random movie from the ones with a decent number of votes
    good = movies[movies["vote_count"] >= 500]
    st.session_state.movie = random.choice(list(good.index))


with st.sidebar:
    st.header("How to use")
    st.write("1. Pick a movie, or press **Surprise me**.")
    st.write("2. See 5 similar movies.")
    st.write("3. Write your review in the Reviews tab.")
    st.divider()
    min_rating = st.slider("Show recommendations rated at least", 0.0, 8.0, 0.0, 0.5)
    st.caption("BCA Project: content-based filtering with TF-IDF and cosine similarity")

st.title("🎬 Movie Review & Recommendation System")
st.write(f"Liked a movie? Find similar ones from **{len(movies):,}** titles.")
tab1, tab2, tab3 = st.tabs(["🎬 Recommendations", "⭐ Reviews & Ratings", "📊 Analytics"])

# ---------- Tab 1 ----------
with tab1:
    choice = st.selectbox("Search a movie (type its name)", movies.index,
                          format_func=movie_name, key="movie")
    st.button("🎲 Surprise me", on_click=surprise_me)
    m = movies.loc[choice]

    with st.container(border=True):
        st.subheader(m["title"])
        st.caption(" • ".join(m["genre_list"]) or "Genre not available")
        a, b, c = st.columns(3)
        a.metric("Rating", f"{m['vote_average']}/10")
        b.metric("Votes", f"{int(m['vote_count']):,}")
        c.metric("Release Date", m["release_date"] or "N/A")
        st.write("**Director:**", m["director"] or "N/A")
        st.write("**Cast:**", m["cast"] or "N/A")
        st.write("**Overview:**", m["overview"] or "N/A")

    st.subheader("Top 5 Recommended Movies")
    # get all matches first, then apply the rating filter and keep five
    matches = recommend(choice, vectors, n=len(movies))
    results = [(i, s) for i, s in matches if movies.at[i, "vote_average"] >= min_rating][:5]
    if not results:
        st.info("No movies found. Try lowering the rating filter or pick another movie.")
    else:
        for col, (i, score) in zip(st.columns(5), results):
            r = movies.loc[i]
            with col.container(border=True):
                st.markdown(f"**{r['title']}**")
                st.write(f"⭐ {r['vote_average']}/10")
                st.caption(f"Genre: {', '.join(r['genre_list']) or 'N/A'}")
                st.caption(f"Director: {r['director'] or 'N/A'}")
                st.progress(min(float(score), 1.0), text=f"Match {score * 100:.1f}%")
                # tell the user which genres both movies share
                common = [g for g in r["genre_list"] if g in m["genre_list"]]
                if common:
                    st.caption("Common: " + ", ".join(common))

# ---------- Tab 2 ----------
with tab2:
    if "reviews" not in st.session_state:
        st.session_state.reviews = load_reviews()

    pick = st.selectbox("Select a movie to review", movies.index, format_func=movie_name)
    movie = movies.loc[pick]
    a, b, c = st.columns(3)
    a.metric("Dataset Rating", f"{movie['vote_average']}/10")
    b.metric("Total Votes", f"{int(movie['vote_count']):,}")
    c.metric("Popularity", f"{movie['popularity']:.1f}")

    with st.form("review_form", clear_on_submit=True):
        user = st.text_input("Your Name")
        stars = st.slider("Star Rating", 1, 5, 3)
        text = st.text_area("Your Review")
        sent = st.form_submit_button("Submit Review")

    if sent:
        if not user.strip() or not text.strip():
            st.warning("Please enter both your name and review.")
        else:
            new = pd.DataFrame([[int(movie["id"]), movie["title"], user.strip(), stars,
                                 text.strip(), get_sentiment(stars)]], columns=COLUMNS)
            # read the file again so reviews saved from other tabs are not lost
            all_reviews = pd.concat([load_reviews(), new], ignore_index=True)
            st.session_state.reviews = all_reviews
            try:
                all_reviews.to_csv(REVIEW_FILE, index=False)
                st.success("Review saved!")
            except OSError:
                st.warning("Review kept for this session, but the file could not be saved.")

    data = st.session_state.reviews
    mine = data[data["movie_id"] == movie["id"]]
    st.subheader("User Reviews")
    if mine.empty:
        st.info("No reviews yet. Be the first one!")
    else:
        st.write(f"Average user rating: **{mine['stars'].mean():.1f}/5** ({len(mine)} reviews)")
        badge = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
        for _, row in mine.iloc[::-1].iterrows():  # newest first
            with st.container(border=True):
                st.text(f"{row['user']}  |  {'★' * int(row['stars'])}")
                st.write(f"{badge[row['sentiment']]} {row['sentiment']}")
                st.text(row["review"])  # plain text, so typed symbols stay as they are

# ---------- Tab 3 ----------
with tab3:
    # at least 500 votes, otherwise a 10/10 from one person would come first
    top = movies[movies["vote_count"] >= 500].nlargest(10, "vote_average")
    bar_chart(top["vote_average"], top["title"], "Top 10 Highest Rated Movies (500+ votes)", "Rating / 10")

    popular = movies.nlargest(10, "popularity")
    bar_chart(popular["popularity"], popular["title"], "Top 10 Most Popular Movies", "Popularity score")

    counts = movies["genre_list"].explode().value_counts().head(10)
    bar_chart(counts.values, counts.index, "Top 10 Movie Genres", "Number of movies")