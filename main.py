from src.data_cleaning import (
    load_data,
    explore_data,
    clean_data,
    validate_data,
    save_data,
    feature_engineering
)

from src.data_analysis import (
    pandas_analysis,
    numpy_analysis
)

from src.visualization import generate_visualizations


def main():

    # Dataset paths
    file_path = "data/hotel_bookings.csv"

    cleaned_file_path = "data/hotel_bookings_cleaned.csv"

    processed_file_path = "data/hotel_bookings_processed.csv"

    print("\n========================================")
    print("     HOTEL RESERVATION EDA PROJECT")
    print("========================================")

    # Step 1: Load the dataset
    df = load_data(file_path)

    # Step 2: Explore the original dataset
    explore_data(df)

    # Step 3: Clean the dataset
    df = clean_data(df)

    # Step 4: Validate the cleaned dataset
    validate_data(df)

    # Step 5: Save the cleaned dataset
    save_data(df, cleaned_file_path)

    print("\nData cleaning completed successfully!")

    # Step 6: Perform feature engineering
    df = feature_engineering(df)

    # Step 7: Save the processed dataset
    save_data(df, processed_file_path)

    print("\nFinal processed dataset shape:")
    print(df.shape)

    # Step 8: Perform Pandas analysis
    pandas_analysis(df)

    # Step 9: Perform NumPy analysis
    numpy_analysis(df)

    print("\nData analysis completed successfully!")

    # Step 10: Generate visualizations
    generate_visualizations(df)

    print("\n========================================")
    print("Hotel Reservation EDA Completed!")
    print("========================================")

    print("\nOriginal Dataset:", file_path)

    print("Cleaned Dataset:", cleaned_file_path)

    print("Processed Dataset:", processed_file_path)

    print("Visualizations: visualizations/")

    print("Final Dataset Shape:", df.shape)


if __name__ == "__main__":
    main()