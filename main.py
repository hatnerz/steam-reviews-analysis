import polars as pl
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Download required NLTK data (runs only once if not already downloaded)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True) # Required for newer NLTK versions
nltk.download('vader_lexicon', quiet=True)

def run_analysis(folder_path, sample_size=50000):
    print("1. Loading and filtering data (Data Cleaning)...")
    
    # Use LazyFrame to minimize memory usage during initial filtering
    q = (
        pl.scan_csv(f"{folder_path}/*.csv", ignore_errors=True)
        .filter(pl.col("voted_up") == False)        # Keep only negative reviews
        .filter(pl.col("playtime_at_review") > 0)   # Remove reviews with zero playtime
        .drop_nulls(subset=["review"])              # Drop empty text entries
    )
    
    # Execute query to load the filtered data into memory
    df = q.collect()
    print(f"Filtered dataset size: {df.height} rows.")

    # ==========================================
    # SUBSET LOGIC (SAMPLING)
    # ==========================================
    if sample_size and sample_size < df.height:
        print(f"Taking a random subset of {sample_size} rows for faster NLP processing...")
        # Use seed=42 for reproducibility (so you get the same random rows each time)
        df = df.sample(n=sample_size, seed=42)
    else:
        print("Processing the entire dataset...")

    print("2. Feature Engineering: Playtime bucketing...")
    # Convert playtime from minutes to hours
    df = df.with_columns((pl.col("playtime_at_review") / 60).alias("hours"))

    # Categorize playtime into discrete buckets
    def categorize_playtime(hours):
        if hours <= 10: return "0-10 hours"
        elif hours <= 50: return "11-50 hours"
        elif hours <= 200: return "51-200 hours"
        elif hours <= 500: return "201-500 hours"
        else: return "500+ hours"

    df = df.with_columns(
        pl.col("hours").map_elements(categorize_playtime, return_dtype=pl.Utf8).alias("playtime_category")
    )

    print("3. Feature Engineering: NLP Sentence-Level Analysis...")
    sia = SentimentIntensityAnalyzer()

    # Improved NLP function: Analyzes sentence by sentence to avoid length bias
    def get_normalized_sentiment(text):
        try:
            sentences = sent_tokenize(str(text))
            if not sentences:
                return 0.0
            
            scores = [sia.polarity_scores(sent)["compound"] for sent in sentences]
            return sum(scores) / len(scores)
        except Exception:
            return 0.0

    # ==========================================
    # TQDM PROGRESS BAR INTEGRATION
    # ==========================================
    # Convert the review column to a Python list for tqdm compatibility
    reviews_list = df["review"].to_list()
    
    # Process reviews with a progress bar
    scores = [get_normalized_sentiment(text) for text in tqdm(reviews_list, desc="NLP Progress")]
    
    # Add the results back to the Polars DataFrame
    df = df.with_columns(pl.Series("compound_score", scores, dtype=pl.Float64))

    # Categorize sentiment into structure types
    def sentiment_label(score):
        if score <= -0.05: return "Toxic"
        elif score >= 0.05: return "Constructive"
        else: return "Neutral"

    df = df.with_columns(
        pl.col("compound_score").map_elements(sentiment_label, return_dtype=pl.Utf8).alias("sentiment_type")
    )

    print("4. Preparing data for visualization...")
    # Convert to Pandas exclusively for Matplotlib/Seaborn compatibility
    pdf = df.to_pandas()
    
    # Enforce logical order for the categorical variable on the X-axis
    order = ["0-10 hours", "11-50 hours", "51-200 hours", "201-500 hours", "500+ hours"]
    pdf['playtime_category'] = pdf['playtime_category'].astype("category")
    pdf['playtime_category'] = pdf['playtime_category'].cat.set_categories(order, ordered=True)

    print("5. Generating charts...")
    sns.set_theme(style="darkgrid")
    
    # --- Chart 1: Average Sentiment Barplot ---
    plt.figure(figsize=(10, 6))
    sns.barplot(data=pdf, x="playtime_category", y="compound_score", order=order, palette="viridis", hue="playtime_category", legend=False)
    plt.title("Average Sentiment of Negative Reviews by Playtime", fontsize=14)
    plt.xlabel("Playtime", fontsize=12)
    plt.ylabel("Average Compound Score (-1 to 1)", fontsize=12)
    plt.axhline(0, color='red', linestyle='--', linewidth=1) 
    plt.tight_layout()
    plt.savefig("graph1_average_sentiment.png", dpi=300)
    plt.close()

    # --- Chart 2: Sentiment Distribution Boxplot ---
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=pdf, x="playtime_category", y="compound_score", order=order, palette="viridis", hue="playtime_category", legend=False)
    plt.title("Distribution of Sentiment Scores (Boxplot)", fontsize=14)
    plt.xlabel("Playtime", fontsize=12)
    plt.ylabel("Compound Score (-1 to 1)", fontsize=12)
    plt.axhline(0, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig("graph2_boxplot_sentiment.png", dpi=300)
    plt.close()

    # --- Chart 3: Dislike Structure (100% Stacked Bar Chart) ---
    all_types = ['Toxic', 'Neutral', 'Constructive']
    cross_tab = pdf.groupby(['playtime_category', 'sentiment_type'], observed=False).size().unstack(fill_value=0)
    
    # Safety Check: Force missing columns to exist (Prevents KeyError)
    for col in all_types:
        if col not in cross_tab.columns:
            cross_tab[col] = 0
            
    # Calculate percentages row-wise
    cross_tab_prop = cross_tab.div(cross_tab.sum(axis=1), axis=0) * 100 

    colors = {"Toxic": "#d62728", "Neutral": "#7f7f7f", "Constructive": "#2ca02c"}
    
    # Plot only existing columns that are in our target list
    ax = cross_tab_prop[all_types].plot(
        kind='bar', stacked=True, figsize=(10, 6), color=[colors[c] for c in all_types]
    )
    plt.title("Internal Structure of Negative Reviews", fontsize=14)
    plt.xlabel("Playtime", fontsize=12)
    plt.ylabel("Percentage (%)", fontsize=12)
    plt.xticks(rotation=0)
    plt.legend(title="Review Type", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("graph3_stacked_sentiment.png", dpi=300)
    plt.close()

    print("Success. Saved 3 files: graph1_average_sentiment.png, graph2_boxplot_sentiment.png, graph3_stacked_sentiment.png")

if __name__ == "__main__":
    run_analysis("data", sample_size=50000)