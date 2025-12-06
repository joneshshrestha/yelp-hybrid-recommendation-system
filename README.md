# Yelp Hybrid Recommendation System

A scalable hybrid recommendation system using collaborative filtering (ALS) and content-based features (Random Forest) built with Apache Spark MLlib.

## 🎯 Project Overview

This project analyzes the **Yelp Open Dataset** (6.9M reviews, 84K users, 46K businesses) to build a recommendation system that predicts user ratings for businesses using:
- **Collaborative Filtering**: ALS (Alternating Least Squares)
- **Content Features**: TF-IDF text features, business categories
- **Hybrid Approach**: Random Forest combining ALS predictions with side features

## 📊 Dataset

- **Reviews**: 6,990,280 reviews (100K sample for local testing)
- **Users**: 2,189,457 users (84K in sample)
- **Businesses**: 160,225 businesses (46K in sample)
- **Size**: ~5GB review.json + 3.1GB user.json + 113MB business.json

## 🛠️ Local Setup (Completed ✓)

### Prerequisites
- Python 3.11+
- Java 17 (installed via Homebrew)
- Conda environment

### Installation Steps

1. **Activate conda environment**:
   ```bash
   conda activate test-env
   ```

2. **Java 17 is already installed**:
   ```bash
   java -version  # Should show openjdk version "17.x.x"
   ```

3. **PySpark and dependencies are installed**:
   - PySpark 4.0.1
   - pandas, matplotlib, seaborn

### Quick Start

```bash
# Set Java environment
export JAVA_HOME=/opt/homebrew/opt/openjdk@17

# Run all verification and sampling in one command
./scripts/quick_start.sh 100000

# Or run steps individually:

# 1. Verify PySpark installation
conda run -n test-env python scripts/verify_pyspark.py

# 2. Create sample data (100K reviews)
conda run -n test-env python scripts/create_sample_data.py --sample-size 100000

# 3. Validate sample data
conda run -n test-env python scripts/test_sample_data.py
```

## 📁 Project Structure

```
yelp-hybrid-recommendation-system/
├── Yelp JSON/
│   └── yelp_dataset/
│       ├── yelp_academic_dataset_review.json      (5.0GB)
│       ├── yelp_academic_dataset_user.json        (3.1GB)
│       └── yelp_academic_dataset_business.json    (113MB)
│
├── data/
│   └── sample/
│       ├── review_sample_100000.json              (100K reviews)
│       ├── user_sample_100000.json                (84K users)
│       └── business_sample_100000.json            (46K businesses)
│
├── scripts/
│   ├── verify_pyspark.py           # Verify PySpark installation
│   ├── create_sample_data.py       # Sample dataset with referential integrity
│   ├── test_sample_data.py         # Validate sample data
│   ├── setup_env.sh                # Environment setup script
│   └── quick_start.sh              # One-command setup and validation
│
├── notebooks/                      # (To be created)
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_preprocessing.ipynb     # Data transformation
│   └── 03_modeling.ipynb          # ML model development
│
└── README.md                       # This file
```

## 📈 Sample Data Statistics

**Review Statistics:**
- Total reviews: 100,000 (1.43% of full dataset)
- Average rating: 3.76
- Rating range: 1.0 - 5.0

**User Statistics:**
- Unique users: 84,146
- Avg reviews per user: 74.0
- Avg user rating: 3.73

**Business Statistics:**
- Unique businesses: 46,165
- Avg reviews per business: 105.7
- Avg business rating: 3.65

**Data Quality:**
- ✓ All datasets load successfully in PySpark
- ✓ No null values in key columns
- ✓ Successful joins: 99,999 records
- ✓ Referential integrity maintained

## 🚀 Next Steps

### Local Development (Current Phase)
1. Create exploratory data analysis notebook
2. Implement data preprocessing pipeline
3. Build and test hybrid ML model locally
4. Generate visualizations (heatmaps, correlation matrices)
5. Document findings

### AWS Deployment (Future Phase)
1. Upload data to S3
2. Create Athena tables
3. Spin up EMR cluster
4. Run full pipeline on complete dataset
5. Generate final report

## 💡 Key Features

### Data Sampling
- **Stratified sampling**: Random 1.43% sample of reviews
- **Linked sampling**: Automatically extracts matching users and businesses
- **Referential integrity**: All IDs in reviews exist in user/business tables
- **Reproducible**: Fixed random seed (42) for consistent results

### PySpark Configuration
- **Local mode**: `local[*]` uses all CPU cores
- **Memory**: 4GB driver memory configured
- **Compatibility**: Java 17 + PySpark 4.0.1

## 📝 Important Notes

### Java Version
PySpark 4.0.1 requires Java 8, 11, or 17. The system had Java 23 which is incompatible. **Solution**: Installed Java 17 via Homebrew and set `JAVA_HOME=/opt/homebrew/opt/openjdk@17`.

### Running PySpark Commands
Always set `JAVA_HOME` before running PySpark:
```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
conda run -n test-env python your_script.py
```

Or use the convenience script:
```bash
./scripts/setup_env.sh conda run -n test-env python your_script.py
```

## 🎓 Project Requirements Checklist

- [x] **Distributed Computing**: Apache Spark/PySpark
- [x] **Athena**: Table creation query ready (for AWS deployment)
- [x] **Machine Learning**: MLlib ALS + RandomForestRegressor
- [x] **Data Size**: >8M rows, ~10GB (full dataset)
- [x] **Sample Data**: 100K sample for local testing
- [ ] **Data Processing**: Preprocessing pipeline (in progress)
- [ ] **Architecture Diagrams**: 2 diagrams (to be created)
- [ ] **Visualizations**: Heatmaps, correlations (to be created)
- [ ] **Report**: 4-page project report (to be created)

## 🔧 Troubleshooting

### "Unable to load native-hadoop library" Warning
This warning is harmless. PySpark falls back to pure Java implementations. Can be ignored for local development.

### Java Version Errors
If you see Java-related errors, verify:
```bash
echo $JAVA_HOME  # Should show /opt/homebrew/opt/openjdk@17
java -version    # Should show version 17.x.x
```

### Memory Issues
If Spark runs out of memory, reduce sample size:
```bash
python scripts/create_sample_data.py --sample-size 50000
```

## 📚 Resources

- [Yelp Dataset Documentation](https://www.yelp.com/dataset/documentation/main)
- [PySpark MLlib Documentation](https://spark.apache.org/docs/latest/ml-guide.html)
- [ALS Documentation](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)

## 📊 Sample Data Preview

```
+----------------------+-----------------------------+--------------+------------+
|           business_id|                business_name|          city|review_stars|
+----------------------+-----------------------------+--------------+------------+
|3OGzmGqWwsyGLkhnxrA9Pw|        Gourmet Pizza Company|         Tampa|         4.0|
|1JtpcHELRrSDoWS80WtzuQ|Chef's Market Cafe & Takeaway|Goodlettsville|         4.0|
|7yPzOek7Af2dKWGYKpcHWA|                Khmer Kitchen|  Philadelphia|         5.0|
+----------------------+-----------------------------+--------------+------------+
```

---

**Status**: ✅ Local environment setup complete. Ready for data analysis and ML modeling.

**Date**: November 25, 2025
