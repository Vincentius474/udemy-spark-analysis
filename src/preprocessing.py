import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, regexp_replace, lower, when, datediff, current_date, to_timestamp,
    length, lit
)
from pyspark.sql.types import IntegerType
from pyspark.ml.feature import (
    Tokenizer, StopWordsRemover, HashingTF, IDF, StringIndexer
)


def configure_windows():
    """Configure Hadoop home for Windows"""
    if os.name == 'nt':
        os.environ['HADOOP_HOME'] = "C:\\hadoop"
        os.environ['HADOOP_USER_CLASSPATH_FIRST'] = 'true'
        os.environ['HADOOP_ROOT_LOGGER'] = 'ERROR,console'
        os.environ['PATH'] = f"{os.environ['HADOOP_HOME']}\\bin;{os.environ['PATH']}"


def initialize_spark():
    """Initialize Spark with Windows configuration"""
    configure_windows()
    return SparkSession.builder \
        .appName("UdemyCoursesPreprocessing") \
        .config("spark.executor.memory", "4g") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()


def load_data(spark, file_path):
    """Load data with validation"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found at: {file_path}")
    
    # remove escape='"' for compatibility if needed
    return spark.read.csv(file_path, header=True, inferSchema=True)


def save_data(df, path):
    """Safe save function for Windows"""
    try:
        df.write.mode('overwrite').parquet(path)
    except Exception as e:
        print(f"Failed to save as parquet: {str(e)}")
        print("Trying alternative format...")
        df.write.mode('overwrite').csv(path + "_csv")


def clean_data(df):
    """Data cleaning tailored to Udemy dataset columns"""
    # Fill missing values
    df = df.fillna({
        'price': 0,
        'num_subscribers': 0,
        'num_reviews': 0,
        'num_lectures': 0,
        'content_duration': 0,
        'level': 'Unknown',
        'subject': 'Unknown'
    })
    
    # Clean text columns
    df = df.withColumn('cleaned_title',
          regexp_replace(lower(col('course_title')), "[^a-z0-9\\s]", ""))
    
    # Handle potential missing description
    if 'description' in df.columns:
        df = df.withColumn('cleaned_description',
              regexp_replace(lower(col('description')), "[^a-z0-9\\s]", ""))
    else:
        df = df.withColumn('cleaned_description', lit(""))
    
    # Convert timestamp safely
    df = df.withColumn(
        'published_date',
        to_timestamp(col('published_timestamp'), "yyyy-MM-dd'T'HH:mm:ss'Z'").cast("date")
    )
    
    return df


def feature_engineering(df):
    """Create features specific to Udemy dataset"""
    # Course age in days
    df = df.withColumn('course_age_days',
          datediff(current_date(), col('published_date')).cast(IntegerType()))
    
    # Engagement metrics
    df = df.withColumn('engagement_ratio',
          when(col('num_subscribers') > 0,
               col('num_reviews') / col('num_subscribers'))
          .otherwise(0.0))
    
    # Price categories
    df = df.withColumn('price_category',
          when(col('price') == 0, 'Free')
          .when(col('price') <= 50, 'Budget')
          .when(col('price') <= 100, 'Standard')
          .otherwise('Premium'))
    
    # Text length features
    df = df.withColumn('title_length', length(col('cleaned_title')))
    df = df.withColumn('description_length', length(col('cleaned_description')))
    
    return df


def prepare_nlp_features():
    """Prepare NLP transformers for description text"""
    tokenizer = Tokenizer(inputCol="cleaned_description", outputCol="words")
    stopwords = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words",
        stopWords=StopWordsRemover.loadDefaultStopWords("english")
    )
    hashing_tf = HashingTF(
        inputCol="filtered_words",
        outputCol="raw_features",
        numFeatures=1000
    )
    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
    
    return tokenizer, stopwords, hashing_tf, idf


def preprocess_categorical():
    """Index categorical columns"""
    return [
        StringIndexer(inputCol=c, outputCol=f"{c}_index")
        for c in ['level', 'subject', 'price_category']
    ]


def main(input_path, output_path):
    spark = initialize_spark()
    
    try:
        # 1. Load data
        print(f"Loading data from: {input_path}")
        raw_df = load_data(spark, input_path)
        print("Original schema:")
        raw_df.printSchema()
        
        # 2. Clean data
        cleaned_df = clean_data(raw_df)
        print("\nAfter cleaning:")
        cleaned_df.select('course_title', 'price', 'num_subscribers').show(5)
        
        # 3. Feature engineering
        processed_df = feature_engineering(cleaned_df)
        print("\nAfter feature engineering:")
        processed_df.select('course_title', 'price_category', 'engagement_ratio').show(5)
        
        # 4. Prepare transformers
        nlp_stages = prepare_nlp_features()
        categorical_indexers = preprocess_categorical()
        
        # 5. Save processed data safely
        save_data(processed_df, output_path)
        print(f"\nData saved to: {output_path}")
        
        return {
            'dataframe': processed_df,
            'nlp_stages': nlp_stages,
            'categorical_indexers': categorical_indexers
        }
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    # Example paths - adjust these to your actual file locations
    input_csv = "../data/raw/udemy_courses.csv"
    output_parquet = "../data/processed/udemy_clean.parquet"
    
    # Run preprocessing
    result = main(input_csv, output_parquet)
    print("\nPreprocessing completed successfully!")
