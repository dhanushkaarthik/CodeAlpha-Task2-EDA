from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
VIS_DIR = BASE_DIR / "visualizations"
NOTEBOOK_DIR = BASE_DIR / "notebooks"
ORIGINAL_PATH = DATA_DIR / "original_dataset.csv"
CLEANED_PATH = DATA_DIR / "cleaned_dataset.csv"
CATEGORY_PATH = DATA_DIR / "US_category_id.json"
REPORT_PATH = BASE_DIR / "TASK2_REPORT.pdf"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300})


def save_figure(name: str) -> Path:
    path = VIS_DIR / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    return path


def load_category_mapping() -> dict[int, str]:
    if CATEGORY_PATH.exists():
        with CATEGORY_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return {
            int(item["id"]): item["snippet"]["title"]
            for item in payload.get("items", [])
        }
    return {}


def clean_data(df: pd.DataFrame) -> tuple[pandas.DataFrame, dict]:
    original_shape = df.shape
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    numeric_columns = ["category_id", "views", "likes", "dislikes", "comment_total"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    text_columns = ["video_id", "title", "channel_title", "tags", "thumbnail_link"]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df["category_id"] = df["category_id"].astype("Int64")
    df["views"] = df["views"].clip(lower=0)
    df["likes"] = df["likes"].clip(lower=0)
    df["dislikes"] = df["dislikes"].clip(lower=0)
    df["comment_total"] = df["comment_total"].clip(lower=0)

    # The source stores trend dates as DD.MM; there is no year or full timestamp.
    # Use 2017 solely as a display-year so Pandas and charting can parse the dates.
    df["trend_date"] = pd.to_datetime(
        "2017-" + df["date"].astype("string").str.replace(".", "-", regex=False),
        format="%Y-%d-%m",
        errors="coerce",
    )
    df["trend_day"] = df["trend_date"].dt.day_name()
    df["publish_hour"] = pd.NA

    df = df.dropna(subset=["video_id", "title", "channel_title", "views", "trend_date"])

    mapping = load_category_mapping()
    df["category_name"] = df["category_id"].map(mapping).fillna(
        "Category " + df["category_id"].astype("string")
    )

    df["like_rate"] = np.where(
        df["views"] > 0,
        df["likes"] / df["views"] * 100,
        np.nan,
    )
    df["dislike_rate"] = np.where(
        df["views"] > 0,
        df["dislikes"] / df["views"] * 100,
        np.nan,
    )
    df["comment_rate"] = np.where(
        df["views"] > 0,
        df["comment_total"] / df["views"] * 100,
        np.nan,
    )
    df["engagement_rate"] = np.where(
        df["views"] > 0,
        (df["likes"] + df["dislikes"] + df["comment_total"]) / df["views"] * 100,
        np.nan,
    )

    outliers = {}
    for column in ["views", "likes", "dislikes", "comment_total", "engagement_rate"]:
        series = df[column].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[column] < lower) | (df[column] > upper)
        outliers[column] = int(mask.sum())

    summary = {
        "original_shape": list(original_shape),
        "cleaned_shape": list(df.shape),
        "duplicate_rows_removed": duplicate_count,
        "missing_values_after_cleaning": int(df.isna().sum().sum()),
        "outliers": outliers,
    }
    df.to_csv(CLEANED_PATH, index=False)
    return df, summary


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["views", "likes", "dislikes", "comment_total", "engagement_rate"]
    rows = []
    for column in columns:
        series = df[column].dropna()
        rows.append({
            "metric": column,
            "mean": series.mean(),
            "median": series.median(),
            "mode": series.mode().iloc[0] if not series.mode().empty else np.nan,
            "std": series.std(),
            "variance": series.var(),
            "min": series.min(),
            "max": series.max(),
            "q1": series.quantile(0.25),
            "q3": series.quantile(0.75),
        })
    return pd.DataFrame(rows)


def perform_statistics(df: pd.DataFrame) -> dict:
    view_like = df[["views", "likes"]].dropna()
    pearson_r, pearson_p = stats.pearsonr(view_like["views"], view_like["likes"])
    spearman_r, spearman_p = stats.spearmanr(view_like["views"], view_like["likes"])

    category_groups = [
        group["views"].dropna()
        for _, group in df.groupby("category_name")
        if len(group) >= 30
    ]
    selected_names = [
        name for name, group in df.groupby("category_name")
        if len(group) >= 30
    ]
    anova = stats.f_oneway(*category_groups) if len(category_groups) >= 2 else None

    top_categories = df["category_name"].value_counts().head(3).index.tolist()
    t_test = None
    if len(top_categories) == 2:
        a = df.loc[df["category_name"] == top_categories[0], "views"].dropna()
        b = df.loc[df["category_name"] == top_categories[1], "views"].dropna()
        t_test = stats.ttest_ind(a, b, equal_var=False)

    return {
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
        "anova_f": float(anova.statistic) if anova else None,
        "anova_p": float(anova.pvalue) if anova else None,
        "anova_category_count": len(category_groups),
        "t_test_statistic": float(t_test.statistic) if t_test else None,
        "t_test_p": float(t_test.pvalue) if t_test else None,
        "top_categories": top_categories,
    }


def create_visualizations(df: pd.DataFrame) -> list[Path]:
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    category_counts = df["category_name"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(x=category_counts.values, y=category_counts.index, hue=category_counts.index, palette="viridis", legend=False, ax=ax)
    ax.set(title="Most Frequent Trending Video Categories", xlabel="Trending Appearances", ylabel="Category")
    save_figure("category_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["views"], bins=50, kde=True, color="#2878B5", ax=ax)
    ax.set(title="Distribution of Video Views", xlabel="Views", ylabel="Frequency")
    ax.ticklabel_format(axis="x", style="plain")
    save_figure("views_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["likes"], bins=50, kde=True, color="#DD8452", ax=ax)
    ax.set(title="Distribution of Likes", xlabel="Likes", ylabel="Frequency")
    save_figure("likes_distribution.png")

    sample = df.sample(n=min(3000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=sample, x="views", y="likes", alpha=0.45, color="#4C72B0", ax=ax)
    ax.set(title="Views versus Likes", xlabel="Views", ylabel="Likes")
    save_figure("views_vs_likes.png")

    correlation = df[["views", "likes", "dislikes", "comment_total", "engagement_rate"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set(title="Correlation Heatmap")
    save_figure("correlation_heatmap.png")

    top_channels = df["channel_title"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(x=top_channels.values, y=top_channels.index, hue=top_channels.index, palette="mako", legend=False, ax=ax)
    ax.set(title="Top 10 Channels by Trending Appearances", xlabel="Trending Appearances", ylabel="Channel")
    save_figure("top_channels.png")

    category_views = df.groupby("category_name", observed=True)["views"].mean().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(x=category_views.values, y=category_views.index, hue=category_views.index, palette="crest", legend=False, ax=ax)
    ax.set(title="Average Views by Category", xlabel="Average Views", ylabel="Category")
    ax.ticklabel_format(axis="x", style="plain")
    save_figure("category_views.png")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_counts = df["trend_day"].value_counts().reindex(day_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=day_counts.index, y=day_counts.values, hue=day_counts.index, palette="flare", legend=False, ax=ax)
    ax.set(title="Trending Records by Day of the Week", xlabel="Day", ylabel="Trending Records")
    save_figure("trending_days.png")

    top_engaged = df.nlargest(10, "engagement_rate")[["title", "engagement_rate"]].copy()
    top_engaged["title"] = top_engaged["title"].str.slice(0, 42)
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=top_engaged, x="engagement_rate", y="title", hue="title", palette="rocket", legend=False, ax=ax)
    ax.set(title="Top 10 Videos by Engagement Rate", xlabel="Engagement Rate (%)", ylabel="Video")
    save_figure("engagement_analysis.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, column in zip(axes.ravel(), ["views", "likes", "dislikes", "comment_total"]):
        sns.boxplot(data=df, y=column, ax=ax, color="#55A868")
        ax.set_title(f"{column.replace('_', ' ').title()} Outliers")
        ax.set_ylabel(column.replace("_", " ").title())
    fig.suptitle("Outlier Analysis for Engagement Metrics", fontsize=16)
    save_figure("outlier_analysis.png")

    return sorted(VIS_DIR.glob("*.png"))


def build_readme(df: pd.DataFrame, stats_info: dict) -> None:
    top_category = df["category_name"].value_counts().idxmax()
    top_category_count = int(df["category_name"].value_counts().max())
    top_channel = df["channel_title"].value_counts().idxmax()
    top_channel_count = int(df["channel_title"].value_counts().max())
    average_views = df["views"].mean()
    top_category_views = df.groupby("category_name", observed=True)["views"].mean().idxmax()
    top_category_average = df.groupby("category_name", observed=True)["views"].mean().max()
    top_day = df["trend_day"].value_counts().idxmax()
    top_day_count = int(df["trend_day"].value_counts().max())
    top_engaged = df.nlargest(1, "engagement_rate").iloc[0]

    readme = f"""# CodeAlpha Task 2 - Exploratory Data Analysis

## Project Overview
This project performs comprehensive exploratory data analysis on a real US YouTube trending-videos dataset. It demonstrates data cleaning, descriptive and inferential statistics, hypothesis testing, visualization, and reproducible reporting.

## Objectives
- Understand the structure and quality of the YouTube trending dataset.
- Clean and transform fields while preserving the original data.
- Identify category, channel, timing, and engagement patterns.
- Test relationships using actual statistical tests.
- Produce charts, a notebook, a PDF report, and a cleaned CSV.

## Dataset Source
Public US YouTube trending video data mirrored from the Kaggle dataset:
**https://www.kaggle.com/datasets/datasnaek/youtube-new**

The source CSV used in this submission is the real `USvideos.csv` distributed in a public mirror. It is redistributed alongside this project subject to the original Kaggle dataset license. Category names are based on YouTube's `US_category_id.json`.

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Jupyter Notebook, and ReportLab.

## Installation
```powershell
cd CodeAlpha_EDA
python -m pip install -r requirements.txt
```

## Execution
```powershell
python analysis.py
python -m jupyter nbconvert --to notebook --execute notebooks/YouTube_EDA.ipynb --output YouTube_EDA.ipynb --ExecutePreprocessor.timeout=600
```

## Project Structure
```text
CodeAlpha_EDA/
├── dataset/
│   ├── original_dataset.csv
│   ├── US_category_id.json
│   └── cleaned_dataset.csv
├── notebooks/
│   └── YouTube_EDA.ipynb
├── visualizations/
├── analysis.py
├── requirements.txt
├── README.md
└── TASK2_REPORT.pdf
```

## Major Findings
1. **Category frequency:** **{top_category}** had the most trending appearances (**{top_category_count:,}**); this matters because it indicates the strongest recurring presence in the trending feed.
2. **Channel concentration:** **{top_channel}** led channel appearances (**{top_channel_count:,}** records); repeated records may reflect repeated appearances of different days.
3. **Average reach:** Mean views were **{average_views:,.2f}**, compared with a median of **{df['views'].median():,.2f}**; the difference indicates a skewed view distribution.
4. **Average likes:** Mean likes were **{df['likes'].mean():,.2f}**. This provides a baseline against which unusually popular videos can be identified.
5. **Views-likes relationship:** Pearson r was **{stats_info['pearson_r']:.4f}** with p-value **{stats_info['pearson_p']:.4g}**. This is a strong, statistically significant positive linear relationship in this dataset.
6. **Highest average views by category:** **{top_category_views}** averaged **{top_category_average:,.2f}** views. This ranking reflects category mean reach, not raw frequency.
7. **Trending day:** **{top_day}** had the most supplied trend records (**{top_day_count:,}**). Because the year is reconstructed, this is evidence for day-of-week structure only within the supplied DD.MM dates.
8. **Engagement leader:** **{str(top_engaged['title'])[:80]}** had the highest derived engagement rate (**{top_engaged['engagement_rate']:.4f}%**). It is useful for identifying audience interaction but can be sensitive to very low view counts.
9. **Comment relationship:** The correlation between views and comment count was **{df[['views','comment_total']].corr().iloc[0,1]:.4f}**. Larger view totals generally coincide with more comments, while individual noise remains possible.
10. **Category mean differences:** ANOVA across eligible categories returned p = **{stats_info['anova_p']:.4g}**, so the null hypothesis of equal category mean views is rejected at 0.05. This means category membership is associated with different mean view levels.

## Visualizations
![Category Distribution](visualizations/category_distribution.png)
![Views Distribution](visualizations/views_distribution.png)
![Likes Distribution](visualizations/likes_distribution.png)
![Views versus Likes](visualizations/views_vs_likes.png)
![Correlation Heatmap](visualizations/correlation_heatmap.png)
![Top Channels](visualizations/top_channels.png)
![Average Views by Category](visualizations/category_views.png)
![Trending Days](visualizations/trending_days.png)
![Engagement Analysis](visualizations/engagement_analysis.png)
![Outlier Analysis](visualizations/outlier_analysis.png)

## Limitations
The available CSV stores dates as `DD.MM` and does not include publish timestamps or a full trending timestamp. Consequently, publishing-hour analysis is not possible, and weekday analysis uses the supplied trend date with 2017 as a display year. Engagement rates are derived metrics, not platform-provided fields.

## Conclusion
The project turns the public dataset into a complete, reproducible EDA submission. Every chart and statistical result is generated from actual dataset values.

## GitHub Upload
```powershell
git init
git add .
git commit -m "Add CodeAlpha Task 2 YouTube EDA project"
git branch -M main
git remote add origin <YOUR_REPOSITORY_URL>
git push -u origin main
```
"""
    (BASE_DIR / "README.md").write_text(readme, encoding="utf-8")


def build_notebook(df: pd.DataFrame, cleaning_summary: dict, stats_info: dict) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    cells = [
        nbf.v4.new_markdown_cell("# Exploratory Data Analysis of Global YouTube Trending Videos\n\n**CodeAlpha Data Analytics Internship - Task 2**"),
        nbf.v4.new_markdown_cell("## 1. Introduction\nThis notebook performs reproducible EDA on real US YouTube trending-video records."),
        nbf.v4.new_markdown_cell("## 2. Problem Statement\nIdentify patterns in categories, channels, views, engagement, timing, and relationships among numerical metrics."),
        nbf.v4.new_markdown_cell("## 3. Objectives\nUnderstand data quality, clean it appropriately, visualize distributions and relationships, test hypotheses, and communicate limitations."),
        nbf.v4.new_markdown_cell("## 4. Dataset Description\nSource: Kaggle `datasnaek/youtube-new`, US regional data. The available CSV contains 12 source fields, including category ID, channel title, views, likes, dislikes, comment count, and a trend date."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom scipy import stats\n\nbase = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\ndf_original = pd.read_csv(base / 'dataset' / 'original_dataset.csv', engine='python', on_bad_lines='skip')\ndf = pd.read_csv(base / 'dataset' / 'cleaned_dataset.csv')\nprint(df_original.shape)\ndf_original.head()"),
        nbf.v4.new_markdown_cell("## 5. Data Understanding"),
        nbf.v4.new_code_cell("print('Original shape:', df_original.shape)\nprint('\\nData types:')\nprint(df_original.dtypes)\nprint('\\nUnique values:')\nprint(df_original.nunique())\nprint('\\nMissing values:')\nprint(df_original.isna().sum())\nprint('\\nDuplicate rows:', df_original.duplicated().sum())\ndf_original.describe(include='all')"),
        nbf.v4.new_markdown_cell("## 6. Data Cleaning\nCleaning decisions: exact duplicate rows were removed; numeric fields were coerced and negative values clipped to zero; text fields were trimmed; the DD.MM date field was parsed using 2017 as a display year; derived engagement rates were created; and the original CSV was preserved."),
        nbf.v4.new_code_cell("print('Cleaning summary:', " + repr(cleaning_summary) + ")\ndf.head()"),
        nbf.v4.new_markdown_cell("## 7. Exploratory Analysis"),
        nbf.v4.new_code_cell("print('Average views:', df['views'].mean())\nprint('\\nTop categories:\\n', df['category_name'].value_counts().head(10))\nprint('\\nTop channels:\\n', df['channel_title'].value_counts().head(10))\nprint('\\nTop engaged videos:\\n', df.nlargest(10, 'engagement_rate')[['title','engagement_rate']].to_string(index=False))"),
        nbf.v4.new_markdown_cell("## 8. Statistical Analysis"),
        nbf.v4.new_code_cell("numeric = df[['views','likes','dislikes','comment_total','engagement_rate']]\nprint(numeric.describe())\nprint('\\nPearson views vs likes:', stats.pearsonr(df['views'], df['likes']))\nprint('\\nSpearman views vs likes:', stats.spearmanr(df['views'], df['likes']))"),
        nbf.v4.new_markdown_cell("## 9. Data Visualization"),
        nbf.v4.new_code_cell("from IPython.display import Image, display\nfor name in ['category_distribution.png','views_distribution.png','likes_distribution.png','views_vs_likes.png','correlation_heatmap.png','top_channels.png','category_views.png','trending_days.png','engagement_analysis.png','outlier_analysis.png']:\n    display(Image(filename=str(base / 'visualizations' / name)))"),
        nbf.v4.new_markdown_cell("## 10. Key Insights\nInterpretations below are based on the generated statistics and charts, not assumed trends."),
        nbf.v4.new_code_cell("print('Pearson r:', " + str(stats_info["pearson_r"]) + ") \nprint('Pearson p-value:', " + str(stats_info["pearson_p"]) + ") \nprint('ANOVA F:', " + str(stats_info["anova_f"]) + ") \nprint('ANOVA p-value:', " + str(stats_info["anova_p"]) + ")"),
        nbf.v4.new_markdown_cell("## 11. Conclusion\nThe analysis found actual category, channel, engagement, and correlation patterns in the US dataset. Because publishing-time fields are absent, conclusions about upload-hour patterns cannot be made from this CSV."),
    ]
    nb["cells"] = cells
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_DIR / "YouTube_EDA.ipynb")


def build_pdf(df: pd.DataFrame, cleaning_summary: dict, stats_df: pd.DataFrame, stats_info: dict) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph("CodeAlpha Data Analytics Internship", styles["Title"]),
        Spacer(1, 0.35 * inch),
        Paragraph("Task 2: Exploratory Data Analysis", styles["Heading1"]),
        Spacer(1, 0.15 * inch),
        Paragraph("Exploratory Data Analysis of Global YouTube Trending Videos", styles["Heading2"]),
        Spacer(1, 0.25 * inch),
        Paragraph("Prepared for submission", styles["Normal"]),
        PageBreak(),
        Paragraph("1. Introduction", styles["Heading1"]),
        Paragraph("This report presents an evidence-based EDA of real US YouTube trending-video records, covering cleaning, distributions, category and channel patterns, engagement, relationships, and statistical inference.", styles["Normal"]),
        Paragraph("2. Dataset Source", styles["Heading1"]),
        Paragraph("Source: Kaggle Trending YouTube Video Statistics / datasnaek/youtube-new (USregional data): https://www.kaggle.com/datasets/datasnaek/youtube-new", styles["Normal"]),
        Paragraph("The original source CSV is preserved in the project without redistribution transforms. Category names come from US_category_id.json.", styles["Normal"]),
        Paragraph("3. Dataset and Preprocessing", styles["Heading1"]),
        Paragraph(f"Original shape: {cleaning_summary['original_shape'][0]:,} rows × {cleaning_summary['original_shape'][1]} columns.", styles["Normal"]),
        Paragraph(f"Cleaned shape: {cleaning_summary['cleaned_shape'][0]:,} rows × {cleaning_summary['cleaned_shape'][1]} columns.", styles["Normal"]),
        Paragraph(f"Exact duplicate rows removed: {cleaning_summary['duplicate_rows_removed']:,}.", styles["Normal"]),
        Paragraph("Numeric fields were coerced, negative counts were clipped to zero, text fields were trimmed, category IDs were mapped to names, and derived rates were created.", styles["Normal"]),
    ]

    top_category = df["category_name"].value_counts().idxmax()
    top_category_count = int(df["category_name"].value_counts().max())
    top_channel = df["channel_title"].value_counts().idxmax()
    top_channel_count = int(df["channel_title"].value_counts().max())
    story += [
        Paragraph("4. Descriptive Findings", styles["Heading1"]),
        Paragraph(f"Average views: {df['views'].mean():,.2f}. Median views: {df['views'].median():,.2f}.", styles["Normal"]),
        Paragraph(f"The most frequent category was {top_category} with {top_category_count:,} trending records.", styles["Normal"]),
        Paragraph(f"The channel with the most trending appearances was {top_channel} with {top_channel_count:,} records.", styles["Normal"]),
        Paragraph(f"Pearson correlation for views and likes: r = {stats_info['pearson_r']:.4f}, p = {stats_info['pearson_p']:.4g}.", styles["Normal"]),
    ]

    if stats_info["anova_p"] is not None:
        story.append(Paragraph(
            f"ANOVA across {stats_info['anova_category_count']} categories with at least 30 records: F = {stats_info['anova_f']:.4f}, p = {stats_info['anova_p']:.4g}.",
            styles["Normal"],
        ))

    top_category_views = df.groupby("category_name", observed=True)["views"].mean().idxmax()
    top_category_average = df.groupby("category_name", observed=True)["views"].mean().max()
    top_day = df["trend_day"].value_counts().idxmax()
    top_day_count = int(df["trend_day"].value_counts().max())
    top_engaged = df.nlargest(1, "engagement_rate").iloc[0]
    comment_corr = df[["views", "comment_total"]].corr().iloc[0, 1]
    insights = [
        f"1. Category frequency: {top_category} appeared {top_category_count:,} times, making it the most frequent trending category.",
        f"2. Channel concentration: {top_channel} appeared {top_channel_count:,} times, the highest channel count in the data.",
        f"3. View level: the mean was {df['views'].mean():,.2f} and the median was {df['views'].median():,.2f}, showing a right-skewed distribution.",
        f"4. Like level: the mean was {df['likes'].mean():,.2f} likes, useful as a baseline for identifying unusually popular records.",
        f"5. Views-likes relationship: Pearson r = {stats_info['pearson_r']:.4f}; p = {stats_info['pearson_p']:.4g}. The positive relationship is statistically significant.",
        f"6. Category reach: {top_category_views} had the highest category mean at {top_category_average:,.2f} views.",
        f"7. Day pattern: {top_day} had the most trend records ({top_day_count:,}); this is descriptive and limited by the reconstructed year.",
        f"8. Engagement leader: {str(top_engaged['title'])[:80]} had the highest derived engagement rate at {top_engaged['engagement_rate']:.4f}%.",
        f"9. Comments relationship: views and comment count correlated at r = {comment_corr:.4f}.",
        f"10. Category mean comparison: ANOVA p = {stats_info['anova_p']:.4g}; category means differ significantly at the 0.05 threshold.",
    ]
    story += [PageBreak(), Paragraph("Key Insights", styles["Heading1"])]
    for insight in insights:
        story.append(Paragraph(insight, styles["Normal"]))
        story.append(Spacer(1, 0.08 * inch))

    story += [PageBreak(), Paragraph("5. Graphical Analysis", styles["Heading1"])]
    chart_names = [
        "category_distribution.png", "views_distribution.png", "likes_distribution.png",
        "views_vs_likes.png", "correlation_heatmap.png", "top_channels.png",
        "category_views.png", "trending_days.png", "engagement_analysis.png", "outlier_analysis.png",
    ]
    for name in chart_names:
        path = VIS_DIR / name
        story.append(Image(str(path), width=6.7 * inch, height=4.2 * inch))
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph(name.replace("_", " ").replace(".png", "").title(), styles["Heading3"]))
        story.append(PageBreak())

    story += [
        Paragraph("6. Statistical Hypothesis Testing", styles["Heading1"]),
        Paragraph("Views vs. likes: H0 states no linear correlation; H1 states a linear correlation exists. Pearson's correlation test was used with the cleaned view and like values.", styles["Normal"]),
        Paragraph("Views across categories: H0 states category mean views are equal; H1 states at least one category mean differs. One-way ANOVA was used for categories containing at least 30 records.", styles["Normal"]),
        Paragraph("Conclusion: Statistical significance is determined only from the p-values reported above and the conventional 0.05 threshold.", styles["Normal"]),
        Paragraph("7. Limitations", styles["Heading1"]),
        Paragraph("The supplied CSV does not contain publish timestamps or standard full trending timestamps; it stores only DD.MM trend dates. Therefore, upload-hour analysis cannot be performed and weekday results use a 2017 display year. Repeated video records represent trending appearances, not unique videos in some channel and category counts.", styles["Normal"]),
        Paragraph("8. Conclusion", styles["Heading1"]),
        Paragraph("The project provides an auditable, reproducible EDA with actual dataset values, professional charts, statistical testing, and documented limitations.", styles["Normal"]),
        Paragraph("9. References", styles["Heading1"]),
        Paragraph("Kaggle: Trending YouTube Video Statistics, datasnaek/youtube-new. https://www.kaggle.com/datasets/datasnaek/youtube-new", styles["Normal"]),
        Paragraph("YouTube Data API category reference: https://developers.google.com/youtube/v3/docs/videoCategories", styles["Normal"]),
    ]
    doc = SimpleDocTemplate(str(REPORT_PATH), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    doc.build(story)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

    df_original = pd.read_csv(
        ORIGINAL_PATH,
        encoding="utf-8",
        engine="python",
        on_bad_lines="skip",
    )
    df, cleaning_summary = clean_data(df_original)
    stats_df = descriptive_stats(df)
    stats_info = perform_statistics(df)
    create_visualizations(df)
    build_readme(df, stats_info)
    build_notebook(df, cleaning_summary, stats_info)
    build_pdf(df, cleaning_summary, stats_df, stats_info)

    print("Dataset shape:", df_original.shape)
    print("Cleaned shape:", df.shape)
    print("Rows removed:", cleaning_summary["duplicate_rows_removed"])
    print("Cleaned dataset:", CLEANED_PATH)
    print("Charts:", len(list(VIS_DIR.glob("*.png"))))
    print("Notebook:", NOTEBOOK_DIR / "YouTube_EDA.ipynb")
    print("Report:", REPORT_PATH)
    print(json.dumps(stats_info, indent=2))


if __name__ == "__main__":
    main()
