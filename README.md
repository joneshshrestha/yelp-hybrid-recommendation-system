# Yelp Hybrid Recommendation System (ALS + Random Forest Hybrid)

CSC 555 Mining Big Data  
**Author:** Jonesh Shrestha (2222011)  
**Instructor:** Ahmed Abid  
**Date:** 28 November 2025

## Overview

Online review platforms like Yelp generate large-scale user-business interaction data that enables personalized recommendations. This project builds a **hybrid recommendation system** that predicts Yelp star ratings by combining:

- **Collaborative filtering (ALS)** on user-item interactions
- **Content/context features** (review text embeddings, business categories, user statistics, sentiment) via a **RandomForest** hybrid model

## Objectives

1. Process and analyze a large Yelp review dataset to understand user behavior and business attributes
2. Build a baseline **ALS** collaborative filtering model
3. Improve it using a **hybrid RandomForest** model that augments ALS predictions with side features
4. Evaluate performance, targeting **RMSE < 1.0** (not achieved, but hybrid improves over ALS)

---

## Dataset

Source: **Yelp Open Dataset** ([yelp.com/dataset](https://www.yelp.com/dataset))

### Getting the Data

Due to GitHub file size limitations, the raw dataset files are not included in this repository. To reproduce this project:

1. Download the Yelp Open Dataset from [https://www.yelp.com/dataset](https://www.yelp.com/dataset)
2. Extract the following files to `yelp-data/sample/`:
   - `yelp_academic_dataset_business.json`
   - `yelp_academic_dataset_review.json`
   - `yelp_academic_dataset_user.json`

### Scale (sample used in this project)

- **1,000,000 reviews**
- **558,000 users**
- **127,000 businesses**

Key fields include `review_id`, `user_id`, `business_id`, `stars`, `text`, `date`, and business categories.

Supporting artifacts included in the project:

- Category vocabulary (`yelp-data/processed/category_vocabulary.json`)
- EDA visualizations (rating distributions, word clouds, etc.)
- Model evaluation plots

---

## Architecture

Implemented dataflow:

S3 (raw) → Spark (EDA + preprocessing) → Parquet in S3 (processed) → Athena external table → Spark MLlib (ALS + RF hybrid) → S3 outputs (metrics/plots)

**Architecture Diagram 1: Implemented Dataflow**
![Architecture diagram (implemented)](images/yelp-architecture.webp)

**Architecture Diagram 2: Full Pipeline Sketch**
![Architecture diagram (full pipeline sketch)](images/yelp-architecture-full.webp)

---

## Exploratory Data Analysis (EDA)

EDA was performed in `01_eda_sagemaker.ipynb`.

### Key observations

- **Long-tailed activity:** user review counts range from 1 up to 17,473 reviews; businesses show a similar skew.
- **Strong positive rating bias:** about 46% of reviews are 5-star in the 1M sample.
- **Text length trend:** lower-star reviews tend to be longer and more detailed; higher-star reviews are shorter.
- **Correlations:** stars align most with user and business average ratings (around 0.58 and 0.49), while vote counts (useful/funny/cool) have weak correlation (around 0.07 to 0.03).

### EDA figures

**Rating distribution (1M sample)**
![Distribution of review ratings](images/yelp-01-rating-distribution.webp)

**Reviews over time (2005–2022)**
![Reviews over time](images/yelp-03-reviews-over-time.webp)

**Average review length by rating**
![Average review length by rating](images/yelp-05-text-length-by-rating.webp)

**Correlation matrix heatmap**
![Correlation matrix heatmap](images/yelp-02-correlation-heatmap.webp)

---

## Data Preprocessing and Feature Engineering

Preprocessing and transformation were done in `02_preprocessing_sagemaker.ipynb`. Data was loaded into Spark from S3.

### Filtering and densification

1. Filter to active entities:
   - Users with **more than 3 reviews**
   - Businesses with **more than 5 reviews**
2. Apply a **2-core filter** so each remaining user and business appears in at least **two reviews**
3. Remove extreme outliers in review votes and text length using a **3-sigma rule**

Final ML-ready sample after preprocessing:

- **511,820 reviews** (about 51% of the original 1M)

### Engineered features

- **Review text TF-IDF**: 500 hashed dimensions
- **Business categories**: multi-hot encoding of top 50 categories
- **Temporal fields**: year, month, hour, day_of_week
- **User-level stats**: user_avg_stars, user_total_reviews
- **Text length**
- **Sentiment**: simple lexicon-based sentiment score

The **hybrid model** uses this subset:  
**ALS prediction + TF-IDF + categories + user_avg_stars + sentiment**

### Train/test split and storage

- 80/20 split using Spark `randomSplit` with fixed seed
- **Train:** 409,396 reviews
- **Test:** 102,424 reviews
- Average ratings are nearly identical (3.86 vs 3.85)

Data was saved as Parquet in S3:

- `s3://jonesh-test/yelp-data/processed/train/`

Athena external table (as used in the report):

```sql
CREATE EXTERNAL TABLE IF NOT EXISTS yelp_reviews_processed (
  review_id STRING,
  user_id STRING,
  business_id STRING,
  stars DOUBLE,
  useful BIGINT,
  funny BIGINT,
  cool BIGINT,
  text_length INT,
  year INT,
  month INT,
  hour INT,
  day_of_week INT,
  user_avg_stars DOUBLE,
  user_total_reviews BIGINT,
  sentiment FLOAT
)
STORED AS PARQUET
LOCATION 's3://jonesh-test/yelp-data/processed/train/'
TBLPROPERTIES ('parquet.compression'='SNAPPY');
```

---

## Modeling

Modeling was done in `03_modeling_sagemaker.ipynb` by reading the processed Parquet data from S3 into Spark.

### 1) Baseline: ALS collaborative filtering

- Model: ALS regressor on `(user_id, business_id) → stars`
- Hyperparameter tuning: small 2-fold CV grid
- Best configuration:

  - `rank = 10`
  - `regParam = 0.5`
  - default `maxIter = 10`

### 2) Hybrid: RandomForestRegressor stacked on ALS + side features

- Model: RandomForestRegressor predicting `stars`
- Input features (stacked):

  - ALS prediction
  - text TF-IDF embeddings
  - category vectors
  - user_avg_stars
  - sentiment

- Feature assembly: Spark `VectorAssembler`
- RF hyperparameter selection: manual search on a 30% training sample to keep training tractable
- Final configuration:

  - `numTrees = 80`
  - `maxDepth = 10`

---

## Evaluation and Results

All models were trained on the 80% split and evaluated on the 20% test split.

### Baseline ALS (tuned and clipped)

- Train RMSE ≈ 0.74
- Test RMSE ≈ 1.55
- Test MAE ≈ 1.25
- R² ≈ -0.44

### Hybrid Random Forest (80 trees, depth 10)

- Test RMSE ≈ 1.43
- Test MAE ≈ 1.05
- R² ≈ -0.22
- Improvement over ALS:

  - about **8%** RMSE improvement
  - about **16%** MAE improvement

**Model comparison plot**
![RMSE/MAE/R2 comparison](images/yelp-01-model-comparison.webp)

---

## Feature Importance and Error Analysis

### Grouped feature importance (hybrid model)

- ALS_prediction dominates (~0.77)
- user_avg_stars (~0.12)
- sentiment (~0.06)
- TF-IDF (~0.05)
- categories (~0.00, nearly negligible)

![Feature importance (grouped)](images/yelp-02-feature-importance.webp)

### Predicted vs actual and residuals

Residuals still show some skew, but the hybrid reduces part of the ALS bias, especially on very positive ratings.

![Predicted vs actual and residuals](images/yelp-03-residuals-analysis.webp)

---

## Challenges and How They Were Addressed

- **Sparsity from long-tailed usage** hurt ALS

  - Addressed by filtering to active users/businesses and applying a 2-core filter

- **High-dimensional text and categories** created memory pressure

  - Addressed by hashing TF-IDF into 500 dimensions and keeping only top 50 categories

- **Controlling RF complexity and training cost** on EMR

  - Used an 80/20 split with fixed seed and limited RF capacity (depth 10, 80 trees) chosen from a manual search on a 30% sample

- **Scale and iteration speed**

  - Spark parallelism made 1M+ rows manageable, and Athena enabled fast ad-hoc queries over Parquet in S3

---

## Conclusion and Future Work

This project built a hybrid recommender that **outperforms a pure ALS baseline** with **Test RMSE ≈ 1.43**, though the **RMSE < 1.0** target was not met.

Future work directions mentioned:

- richer text modeling (e.g., BERT)
- addressing negative R² through better features or reweighting
- moving toward real-time deployment patterns (EMR-backed) with Kafka-style streaming

---

## Notebooks

- `01_eda_sagemaker.ipynb`
- `02_preprocessing_sagemaker.ipynb`
- `03_modeling_sagemaker.ipynb`
