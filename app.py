
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="StackTag AI",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ChatGPT_ML_TFIDF_LogisticRegression.joblib"


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    color: #F7F8FC;
}
[data-testid="stMain"] p,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stMetricLabel"],
[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color: #1F2937 !important;
}

/* Keep the welcome banner text white */
.hero,
.hero h1 {
    color: white !important;
}

.hero p {
    color: #DBEAFE !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338CA);
    padding: 38px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #DBEAFE;
    font-size: 16px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #172554;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5E7EB;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 43px;
}

div[data-testid="stSidebar"] {
    background-color: #EEF2FF;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
    model_classes = model.named_steps["classifier"].classes_

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# ==================================================
# 4. PREDICTION FUNCTION
# ==================================================

def predict_tags(title, top_k=5):

    probabilities = model.predict_proba([title])[0]

    top_indices = probabilities.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "Tag": str(model_classes[index]),
            "Probability": float(probabilities[index])
        })

    return results


# ==================================================
# 5. NAVIGATION CALLBACK
# ==================================================

def navigate_to(page_name):
    st.session_state["page"] = page_name


if "page" not in st.session_state:
    st.session_state["page"] = "🏠 Home"


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 🏷️ StackTag AI")

    st.caption("Intelligent Stack Overflow Tag Prediction")

    st.divider()

    st.radio(
        "NAVIGATION",
        [
            "🏠 Home",
            "🔍 Single Prediction",
            "📂 Batch Prediction",
            "ℹ️ About"
        ],
        key="page"
    )

    st.divider()

    st.markdown("### 🤖 Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Features:** TF-IDF")
    st.write(f"**Available tags:** {len(model_classes)}")

    st.divider()

    st.caption("Built with Python, Scikit-learn and Streamlit")


page = st.session_state["page"]


# ==================================================
# 7. HOME PAGE
# ==================================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to StackTag AI 🚀</h1>
        <p>
        Discover the most relevant Stack Overflow tags
        using Machine Learning.
        Turn programming question titles into intelligent predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Prediction Model", "Logistic Regression")
    col2.metric("Available Tags", len(model_classes))
    col3.metric("Test Accuracy", "53.97%")

    st.markdown(
        '<p class="section-title">What would you like to do?</p>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.subheader("🔍 Single Prediction")

            st.write(
                "Enter a programming question and discover "
                "the most likely Stack Overflow tags."
            )

            st.button(
                "Try Single Prediction →",
                key="home_single",
                use_container_width=True,
                on_click=navigate_to,
                args=("🔍 Single Prediction",)
            )

    with c2:

        with st.container(border=True):

            st.subheader("📂 Batch Prediction")

            st.write(
                "Upload a CSV file containing multiple questions "
                "and predict their tags together."
            )

            st.button(
                "Try Batch Prediction →",
                key="home_batch",
                use_container_width=True,
                on_click=navigate_to,
                args=("📂 Batch Prediction",)
            )

    st.markdown(
        '<p class="section-title">💡 Example Question</p>',
        unsafe_allow_html=True
    )

    st.info("How do I read a CSV file using Python?")

    st.caption(
        "Our trained TF-IDF and Logistic Regression model "
        "ranks the most likely programming tags."
    )


# ==================================================
# 8. SINGLE QUESTION PREDICTION
# ==================================================

elif page == "🔍 Single Prediction":

    st.title("🔍 Single Question Prediction")

    st.write(
        "Enter a programming question to discover its likely tags."
    )

    examples = [
        "Choose an example...",
        "How do I read a CSV file using Python?",
        "How can I connect to MySQL using PHP?",
        "How do I create a React component?",
        "How can I reverse a string in Java?",
        "How do I sort a list in C++?"
    ]

    example = st.selectbox(
        "Try an example question",
        examples
    )

    default_question = (
        "" if example == examples[0] else example
    )

    question = st.text_area(
        "Your programming question",
        value=default_question,
        placeholder="Type your question here...",
        height=120
    )

    top_k = st.slider(
        "Number of tags to predict",
        min_value=1,
        max_value=min(10, len(model_classes)),
        value=min(5, len(model_classes))
    )

    if st.button(
        "✨ Predict Tags",
        type="primary",
        use_container_width=True
    ):

        if not question.strip():

            st.warning("Please enter a question first.")

        elif len(question.strip()) < 5:

            st.warning("Please enter a more descriptive question.")

        else:

            results = predict_tags(
                question.strip(),
                top_k
            )

            st.success("Prediction completed successfully!")

            st.markdown("### 🎯 Predicted Tags")

            for rank, result in enumerate(results, start=1):

                col1, col2 = st.columns([1, 4])

                with col1:
                    st.markdown(
                        f"**#{rank}  {result['Tag']}**"
                    )

                with col2:
                    st.progress(result["Probability"])

                    st.caption(
                        f"{result['Probability'] * 100:.2f}% probability"
                    )

            st.markdown("### 📊 Prediction Details")

            results_df = pd.DataFrame(results)

            results_df["Probability"] = (
                results_df["Probability"] * 100
            ).round(2)

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Prediction",
                data=results_df.to_csv(index=False),
                file_name="stacktag_prediction.csv",
                mime="text/csv"
            )

            st.caption(
                "Probabilities are model estimates, not guarantees "
                "that a tag is correct."
            )


# ==================================================
# 9. BATCH CSV PREDICTION
# ==================================================

elif page == "📂 Batch Prediction":

    st.title("📂 Batch Question Prediction")

    st.write(
        "Upload a CSV file containing a column named "
        "`title` to predict tags for multiple questions."
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        key="batch_upload"
    )

    top_k = st.slider(
        "Number of tags per question",
        min_value=1,
        max_value=min(10, len(model_classes)),
        value=min(5, len(model_classes)),
        key="batch_top_k"
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if "title" not in df.columns:

                st.error(
                    "Your CSV must contain a column named 'title'."
                )

            elif df.empty:

                st.warning("Your CSV file is empty.")

            elif len(df) > 10000:

                st.error(
                    "Please upload a file with no more than 10,000 rows."
                )

            else:

                st.success(
                    f"Uploaded successfully: {len(df)} questions"
                )

                st.markdown("### 👀 Preview Your Data")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "🚀 Predict All Questions",
                    type="primary",
                    use_container_width=True
                ):

                    valid_titles = (
                        df["title"]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                    )

                    result_rows = []

                    progress = st.progress(0)

                    status = st.empty()

                    for index, title in enumerate(valid_titles):

                        if title:

                            predictions = predict_tags(
                                title,
                                top_k
                            )

                            row = {
                                "Question": title,
                                "Top Predicted Tag": predictions[0]["Tag"],
                                "Top Probability (%)": round(
                                    predictions[0]["Probability"] * 100,
                                    2
                                )
                            }

                            for rank, prediction in enumerate(
                                predictions, 1
                            ):

                                row[f"Tag {rank}"] = prediction["Tag"]

                                row[f"Probability {rank} (%)"] = round(
                                    prediction["Probability"] * 100,
                                    2
                                )

                        else:

                            row = {
                                "Question": "",
                                "Top Predicted Tag": "Missing title",
                                "Top Probability (%)": None
                            }

                        result_rows.append(row)

                        progress.progress(
                            (index + 1) / len(valid_titles)
                        )

                        status.write(
                            f"Processing question {index + 1} "
                            f"of {len(valid_titles)}"
                        )

                    result_df = pd.DataFrame(result_rows)

                    st.session_state["batch_results"] = result_df

                    progress.empty()
                    status.empty()

                    st.success(
                        "All questions have been processed!"
                    )

                if "batch_results" in st.session_state:

                    result_df = st.session_state["batch_results"]

                    st.markdown("### 📊 Prediction Results")

                    st.metric(
                        "Questions Processed",
                        len(result_df)
                    )

                    st.dataframe(
                        result_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "⬇️ Download All Predictions",
                        data=result_df.to_csv(index=False),
                        file_name="stacktag_batch_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(
                f"Could not process this CSV file: {error}"
            )


# ==================================================
# 10. ABOUT PAGE
# ==================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About StackTag AI")

    st.markdown("""
    StackTag AI is a Machine Learning project designed to predict
    primary Stack Overflow tags based on question titles.

    The goal is to explore how Natural Language Processing can
    help classify programming-related questions.
    """)

    st.divider()

    st.subheader("🧠 Models Developed")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### TF-IDF + Logistic Regression")

            st.metric("Test Accuracy", "53.97%")

            st.write(
                "A traditional Machine Learning approach using "
                "TF-IDF text features and Logistic Regression."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### BiLSTM")

            st.metric("Test Accuracy", "43.54%")

            st.write(
                "A Deep Learning approach using a Bidirectional "
                "Long Short-Term Memory network."
            )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - PyTorch
    - TF-IDF
    - FastAPI
    - Streamlit
    - Git and GitHub
    """)

    st.divider()

    st.markdown(
        "[View the project on GitHub](https://github.com/Maniyagupta/stackoverflow-tag-prediction-api)"
    )
