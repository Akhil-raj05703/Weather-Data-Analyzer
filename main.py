import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Configuration ----------------
FILE_PATH = "./Weather Data Analyzer/weather_dataset.csv"


# ---------------- Load Data ----------------
def load_data(file_path):
    """Load CSV into DataFrame."""
    try:
        df = pd.read_csv(file_path)
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
        df = df.dropna() 
        df = df[~df.index.duplicated(keep="first")]  
        print(f"Data loaded: {len(df)} records")
        return df
    except FileNotFoundError:
        print(f"Error: '{file_path}' not found.")
        return None
    except Exception as e:
        print("Error loading data:", e)
        return None


# ---------------- Analysis ----------------
def perform_analysis(df):
    """Compute monthly aggregates."""
    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    monthly = df.resample("ME").agg(
        {
            "temperature": "mean",
            "rainfall": "sum",
            "wind_speed": "mean",
            "humidity": "mean",
        }
    )
    monthly["YearMonth"] = monthly.index.to_period("M").astype(str)
    return monthly


# ---------------- Visualizations ----------------
def generate_visualizations(df, monthly):
    """Plot temperature trend, rainfall distribution, wind vs humidity, and correlation heatmap."""
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(top=0.88, hspace=0.4, wspace=0.3)
    fig.suptitle("Weather Data Analysis Summary", fontsize=18, fontweight="bold", y=0.95)

    # Monthly temperature trend
    sns.lineplot(x=monthly.index, y="temperature", data=monthly, ax=axes[0, 0], color="coral")
    axes[0, 0].set(title="Monthly Avg Temperature", xlabel="Date", ylabel="Temp (°C)")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # Rainfall distribution
    sns.histplot(df["rainfall"], bins=30, kde=True, ax=axes[0, 1], color="skyblue")
    axes[0, 1].set(
        title="Daily Rainfall Distribution", xlabel="Rainfall (mm)", ylabel="Frequency"
    )

    # Wind vs Humidity
    sns.scatterplot(
        x="wind_speed", y="humidity", data=df, alpha=0.6, ax=axes[1, 0], color="green"
    )
    axes[1, 0].set(
        title="Wind Speed vs Humidity", xlabel="Wind Speed", ylabel="Humidity (%)"
    )

    # Correlation heatmap
    corr = df[["temperature", "rainfall", "humidity", "wind_speed"]].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        ax=axes[1, 1],
        cbar_kws={"label": "Correlation"},
    )
    axes[1, 1].set(title="Correlation Matrix")

    plt.show()


# ---------------- Main ----------------
def main():
    df = load_data(FILE_PATH)
    if df is not None and not df.empty:
        monthly = perform_analysis(df)
        print(monthly)
        generate_visualizations(df, monthly)
        print("\nAnalysis complete.")

    elif df is not None:
        print("DataFrame is empty. Cannot perform analysis.")


if __name__ == "__main__":
    main()
