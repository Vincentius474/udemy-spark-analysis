# monitoring.py
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, mean, stddev
import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import pandas as pd
import dash_bootstrap_components as dbc

# Initialize Spark with Windows config
def init_spark():
    if os.name == 'nt':
        os.environ['HADOOP_HOME'] = "C:\\hadoop"
        os.environ['PATH'] = f"{os.environ['HADOOP_HOME']}\\bin;{os.environ['PATH']}"
    
    return SparkSession.builder \
        .appName("UdemyClusterMonitoring") \
        .config("spark.sql.parquet.binaryAsString", "true") \
        .getOrCreate()

def load_clustered_data(spark):
    """Load all clustered datasets"""
    return {
        'kmeans': spark.read.parquet("../data/clustered/udemy_kmeans"),
        'bisecting_kmeans': spark.read.parquet("../data/clustered/udemy_bisecting_kmeans")
    }

def calculate_cluster_stats(df_dict):
    """Calculate statistics for dashboard"""
    stats = {}
    for model_name, df in df_dict.items():
        # Basic cluster stats
        cluster_stats = df.groupBy("prediction").agg(
            count("*").alias("count"),
            mean("price").alias("avg_price"),
            mean("num_subscribers").alias("avg_subscribers"),
            mean("num_reviews").alias("avg_reviews"),
            mean("duration_hours").alias("avg_duration")
        ).toPandas()
        
        # Subject distribution
        subject_dist = df.groupBy("prediction", "subject").count().toPandas()
        
        # Level distribution
        level_dist = df.groupBy("prediction", "level").count().toPandas()
        
        stats[model_name] = {
            'cluster_stats': cluster_stats,
            'subject_dist': subject_dist,
            'level_dist': level_dist
        }
    return stats

def create_dashboard(stats):
    """Create interactive Dash dashboard"""
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    
    # Create dropdown options
    model_options = [{'label': k.replace('_', ' ').title(), 'value': k} 
                    for k in stats.keys()]
    
    app.layout = dbc.Container([
        dbc.Row(dbc.Col(html.H1("Udemy Course Cluster Monitoring"), className="text-center my-4")),
        
        dbc.Row([
            dbc.Col([
                html.Label("Select Clustering Model:"),
                dcc.Dropdown(
                    id='model-selector',
                    options=model_options,
                    value=list(stats.keys())[0]
                )
            ], width=4)
        ]),
        
        dbc.Row([
            dbc.Col(dcc.Graph(id='price-vs-subscribers'), width=6),
            dbc.Col(dcc.Graph(id='cluster-distribution'), width=6)
        ], className="mt-4"),
        
        dbc.Row([
            dbc.Col(dcc.Graph(id='subject-distribution'), width=6),
            dbc.Col(dcc.Graph(id='level-distribution'), width=6)
        ], className="mt-4"),
        
        dbc.Row([
            dbc.Col(html.Div(id='cluster-stats-table'), width=12)
        ], className="mt-4")
    ], fluid=True)

    # Callbacks for interactive components
    @app.callback(
        [Output('price-vs-subscribers', 'figure'),
         Output('cluster-distribution', 'figure'),
         Output('subject-distribution', 'figure'),
         Output('level-distribution', 'figure'),
         Output('cluster-stats-table', 'children')],
        [Input('model-selector', 'value')]
    )
    def update_dashboard(selected_model):
        model_data = stats[selected_model]
        
        # Price vs Subscribers Scatter
        fig1 = px.scatter(
            model_data['cluster_stats'],
            x="avg_price",
            y="avg_subscribers",
            size="count",
            color="prediction",
            hover_name="prediction",
            title=f"{selected_model.replace('_', ' ').title()}: Price vs Subscribers"
        )
        
        # Cluster Distribution
        fig2 = px.bar(
            model_data['cluster_stats'],
            x="prediction",
            y="count",
            color="prediction",
            title="Cluster Distribution"
        )
        
        # Subject Distribution
        fig3 = px.sunburst(
            model_data['subject_dist'],
            path=['prediction', 'subject'],
            values='count',
            title="Subject Distribution by Cluster"
        )
        
        # Level Distribution
        fig4 = px.pie(
            model_data['level_dist'],
            names='level',
            values='count',
            facet_col='prediction',
            title="Level Distribution by Cluster"
        )
        
        # Stats Table
        stats_table = dbc.Table.from_dataframe(
            model_data['cluster_stats'].round(2),
            striped=True,
            bordered=True,
            hover=True
        )
        
        return fig1, fig2, fig3, fig4, stats_table

    return app

def main():
    spark = init_spark()
    
    try:
        print("Loading clustered data...")
        clustered_data = load_clustered_data(spark)
        
        print("Calculating statistics...")
        stats = calculate_cluster_stats(clustered_data)
        
        print("Creating dashboard...")
        app = create_dashboard(stats)
        
        print("Dashboard ready at http://127.0.0.1:8050/")
        app.run(debug=True)
        
    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        spark.stop()

if __name__ == "__main__":
    main()