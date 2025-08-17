# clustering.py (Final Working Version)
from pyspark.sql import SparkSession
from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler,
    StringIndexer,
    OneHotEncoder
)
from pyspark.ml.clustering import KMeans, BisectingKMeans
from pyspark.ml import Pipeline
from pyspark.sql.functions import col, regexp_extract, when
import matplotlib.pyplot as plt
import os
import pandas as pd

def init_spark():
    """Initialize Spark with Windows configuration"""
    if os.name == 'nt':
        os.environ['HADOOP_HOME'] = "C:\\hadoop"
        os.environ['PATH'] = f"{os.environ['HADOOP_HOME']}\\bin;{os.environ['PATH']}"
    
    return SparkSession.builder \
        .appName("UdemyCourseClustering") \
        .config("spark.sql.parquet.binaryAsString", "true") \
        .getOrCreate()

def load_data(spark, path):
    """Load and preprocess data with proper type handling"""
    df = spark.read.parquet(path)
    
    # Convert duration from "X hours" to numeric hours
    df = df.withColumn(
        "duration_hours",
        regexp_extract(col("content_duration"), r"(\d+\.?\d*)", 1).cast("double")
    )
    
    # Handle other numeric columns safely
    numeric_cols = ['price', 'num_subscribers', 'num_reviews', 'num_lectures']
    for col_name in numeric_cols:
        df = df.withColumn(col_name, col(col_name).cast('double'))
    
    return df

def prepare_features(df):
    """Prepare features with proper error handling"""
    # Handle categorical features
    categorical_cols = ['level', 'subject']
    indexers = [
        StringIndexer(inputCol=col_name, outputCol=f"{col_name}_index")
        for col_name in categorical_cols
    ]
    
    encoder = OneHotEncoder(
        inputCols=[f"{col_name}_index" for col_name in categorical_cols],
        outputCols=[f"{col_name}_encoded" for col_name in categorical_cols]
    )
    
    # Assemble all features
    feature_cols = [
        'price', 'num_subscribers', 'num_reviews', 
        'num_lectures', 'duration_hours'
    ] + [f"{col_name}_encoded" for col_name in categorical_cols]
    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
    
    return Pipeline(stages=indexers + [encoder, assembler, scaler]).fit(df)

def find_optimal_k(df, feature_col='scaledFeatures', max_k=8):
    """Find optimal K with proper ClusteringEvaluator usage"""
    from pyspark.ml.evaluation import ClusteringEvaluator
    
    costs = []
    silhouette_scores = []
    evaluator = ClusteringEvaluator()  # No arguments needed for newer versions
    
    for k in range(2, max_k+1):
        try:
            kmeans = KMeans(featuresCol=feature_col, k=k, seed=42)
            model = kmeans.fit(df)
            costs.append(model.summary.trainingCost)
            
            predictions = model.transform(df)
            silhouette = evaluator.evaluate(predictions)
            silhouette_scores.append(silhouette)
            
            print(f"K={k}: Cost={costs[-1]:.2f}, Silhouette={silhouette:.4f}")
        except Exception as e:
            print(f"Error with K={k}: {str(e)}")
            costs.append(float('nan'))
            silhouette_scores.append(float('nan'))
    
    # Plot results if we have valid values
    if any(not pd.isna(x) for x in costs):
        plt.figure(figsize=(10,5))
        plt.subplot(1,2,1)
        plt.plot(range(2,max_k+1), costs, 'bx-')
        plt.xlabel('Number of clusters (K)')
        plt.ylabel('Cost')
        plt.title('Elbow Method')
        
        plt.subplot(1,2,2)
        plt.plot(range(2,max_k+1), silhouette_scores, 'rx-')
        plt.xlabel('Number of clusters (K)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Analysis')
        
        plt.tight_layout()
        plt.savefig("../reports/clustering_metrics.png")
        plt.close()
    
    return costs, silhouette_scores

def train_clustering_model(df, k=4, feature_col='scaledFeatures'):
    """Train models with error handling"""
    models = {}
    
    # K-Means
    try:
        kmeans = KMeans(featuresCol=feature_col, k=k, seed=42)
        kmeans_model = kmeans.fit(df)
        models['kmeans'] = (kmeans_model, kmeans_model.transform(df))
    except Exception as e:
        print(f"K-Means failed: {str(e)}")
    
    # Bisecting K-Means
    try:
        bkm = BisectingKMeans(featuresCol=feature_col, k=k, seed=42)
        bkm_model = bkm.fit(df)
        models['bisecting_kmeans'] = (bkm_model, bkm_model.transform(df))
    except Exception as e:
        print(f"Bisecting K-Means failed: {str(e)}")
    
    return models

def main():
    spark = init_spark()
    
    try:
        # 1. Load and preprocess data
        print("Loading data...")
        df = load_data(spark, "../data/processed/udemy_clean.parquet")
        
        # 2. Prepare features
        print("Preparing features...")
        prep_model = prepare_features(df)
        prepared_df = prep_model.transform(df)
        prepared_df.cache()
        
        # 3. Find optimal K
        print("Finding optimal clusters...")
        costs, silhouette_scores = find_optimal_k(prepared_df)
        
        if len(silhouette_scores) > 0:
            optimal_k = max(range(len(silhouette_scores)), 
                          key=lambda i: silhouette_scores[i] if not pd.isna(silhouette_scores[i]) else -1) + 2
            print(f"Optimal K: {optimal_k}")
            
            # 4. Train models
            print("Training models...")
            models = train_clustering_model(prepared_df, k=optimal_k)
            
            # 5. Save results
            for model_name, (model, clustered_df) in models.items():
                output_path = f"../data/clustered/udemy_{model_name}"
                clustered_df.write.mode('overwrite').parquet(output_path)
                print(f"Saved {model_name} results to {output_path}")
        
        print("Clustering completed successfully!")
        
    except Exception as e:
        print(f"Error in main process: {str(e)}")
    finally:
        spark.stop()
        print("Spark session stopped")

if __name__ == "__main__":
    main()