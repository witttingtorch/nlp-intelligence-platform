from __future__ import annotations

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    window,
    count,
)


def run_spark_stream(
    kafka_bootstrap: str,
    topic: str,
    checkpoint_dir: str,
    output_path: str,
) -> None:
    spark = (
        SparkSession.builder
        .appName("NLPFeatureStreamingJob")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap)
        .option("subscribe", topic)
        .load()
    )

    parsed = (
        df.selectExpr("CAST(value AS STRING)")
          .selectExpr("from_json(value, 'user_id STRING, event_type STRING, ts TIMESTAMP') as data")
          .select("data.*")
    )

    # --------------------------------------------------------
    # Example: 7-day rolling interaction count
    # --------------------------------------------------------

    agg = (
        parsed
        .withWatermark("ts", "1 day")
        .groupBy(
            col("user_id"),
            window(col("ts"), "7 days"),
        )
        .agg(count("*").alias("interaction_count_7d"))
    )

    (
        agg.writeStream
        .outputMode("append")
        .format("parquet")
        .option("checkpointLocation", checkpoint_dir)
        .option("path", output_path)
        .start()
        .awaitTermination()
    )
