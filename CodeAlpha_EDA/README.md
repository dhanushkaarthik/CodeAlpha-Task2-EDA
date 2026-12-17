# CodeAlpha Task 2 - Exploratory Data Analysis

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
1. **Category frequency:** **Entertainment** had the most trending appearances (**1,133**); this matters because it indicates the strongest recurring presence in the trending feed.
2. **Channel concentration:** **The Tonight Show Starring Jimmy Fallon** led channel appearances (**29** records); repeated records may reflect repeated appearances of different days.
3. **Average reach:** Mean views were **915,547.54**, compared with a median of **310,409.50**; the difference indicates a skewed view distribution.
4. **Average likes:** Mean likes were **33,161.38**. This provides a baseline against which unusually popular videos can be identified.
5. **Views-likes relationship:** Pearson r was **0.8256** with p-value **0**. This is a strong, statistically significant positive linear relationship in this dataset.
6. **Highest average views by category:** **Comedy** averaged **1,250,998.10** views. This ranking reflects category mean reach, not raw frequency.
7. **Trending day:** **Wednesday** had the most supplied trend records (**999**). Because the year is reconstructed, this is evidence for day-of-week structure only within the supplied DD.MM dates.
8. **Engagement leader:** **dodie - 6/10** had the highest derived engagement rate (**25.6859%**). It is useful for identifying audience interaction but can be sensitive to very low view counts.
9. **Comment relationship:** The correlation between views and comment count was **0.6480**. Larger view totals generally coincide with more comments, while individual noise remains possible.
10. **Category mean differences:** ANOVA across eligible categories returned p = **3.95e-15**, so the null hypothesis of equal category mean views is rejected at 0.05. This means category membership is associated with different mean view levels.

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
