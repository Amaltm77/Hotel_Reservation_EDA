"""Data loading, inspection, cleaning, and feature engineering."""

from pathlib import Path
import pandas as pd
import numpy as np


# 1. Load the dataset
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df


# 2. Explore the dataset
def explore_data(df):

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nDataset Information:")
    df.info()

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())


# 3. Clean the dataset
def clean_data(df):

    # Create a copy of the original dataset
    df = df.copy()

    # Remove unnecessary index column
    df.drop(columns=["index"], inplace=True)

    print("\nShape after removing index column:")
    print(df.shape)

    # Check for duplicate records
    duplicate_count = df.duplicated().sum()

    print("\nDuplicate rows after removing index column:")
    print(duplicate_count)

    duplicate_percentage = duplicate_count / len(df) * 100

    print(f"Duplicate percentage: {duplicate_percentage:.2f}%")

    # Retain duplicate-looking records because
    # the dataset does not have a unique reservation ID

    # Analyze missing values
    missing_values = df.isnull().sum()

    missing_percentage = (missing_values / len(df)) * 100

    missing_summary = pd.DataFrame({
        "Missing Values": missing_values,
        "Missing Percentage": missing_percentage
    })

    print("\nMissing Value Summary:")
    print(missing_summary[missing_summary["Missing Values"] > 0])

    # Handle missing values
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0)
    df["company"] = df["company"].fillna(0)

    # Verify missing values after imputation
    print("\nMissing values after imputation:")
    print(df.isnull().sum())

    print("\nTotal remaining missing values:")
    print(df.isnull().sum().sum())

    # Convert children to integer
    df["children"] = df["children"].astype(int)

    # Convert agent and company into categories
    df["agent"] = df["agent"].astype(int).astype("category")
    df["company"] = df["company"].astype(int).astype("category")

    # Convert reservation status date to datetime
    df["reservation_status_date"] = pd.to_datetime(
        df["reservation_status_date"],
        format="%d-%m-%y",
        errors="coerce"
    )

    # Define categorical columns
    categorical_columns = [
        "hotel",
        "arrival_date_month",
        "meal",
        "country",
        "market_segment",
        "distribution_channel",
        "reserved_room_type",
        "assigned_room_type",
        "deposit_type",
        "customer_type",
        "reservation_status"
    ]

    # Convert categorical columns
    for column in categorical_columns:
        df[column] = df[column].astype("category")

    # Verify date conversion
    print("\nInvalid dates after conversion:")
    print(df["reservation_status_date"].isnull().sum())

    print("\nConverted reservation status dates:")
    print(df["reservation_status_date"].head())

    print("\nData types after conversion:")
    print(df.dtypes)

    # Identify reservations with zero guests
    zero_guests = (
        df["adults"] + df["children"] + df["babies"]
    ) == 0

    print("\nReservations with zero guests:")
    print(zero_guests.sum())

    print("\nSample zero-guest reservations:")
    print(df.loc[zero_guests, [
        "hotel", "adults", "children", "babies", "is_canceled"
    ]].head())

    # Flag zero-guest reservations
    df["zero_guest_flag"] = zero_guests

    # Identify negative ADR values
    negative_adr = df["adr"] < 0

    print("\nNegative ADR records:")
    print(negative_adr.sum())

    print(df.loc[negative_adr, [
        "hotel", "adr", "is_canceled"
    ]])

    # Replace negative ADR with NaN
    df.loc[negative_adr, "adr"] = np.nan

    print("\nNegative ADR records after cleaning:")
    print((df["adr"] < 0).sum())

    # Detect ADR outliers using IQR
    Q1 = df["adr"].quantile(0.25)
    Q3 = df["adr"].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    adr_outliers = df[
        (df["adr"] < lower_bound) |
        (df["adr"] > upper_bound)
    ]

    print("\nADR Outlier Analysis:")
    print(f"Q1: {Q1:.2f}")
    print(f"Q3: {Q3:.2f}")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Number of ADR Outliers: {len(adr_outliers)}")

    # Retain outliers for further investigation

    print("\nTop 5 highest ADR reservations:")
    print(df.nlargest(5, "adr")[
        ["hotel", "adr", "is_canceled"]
    ])

    # Final missing value summary
    print("\nFinal Missing Value Summary:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Display cleaned dataset information
    print("\nCleaned Dataset Information:")
    df.info(memory_usage="deep")

    return df


# 4. Validate the cleaned dataset
def validate_data(df):

    print("\n========== Final Data Validation ==========")

    print("Total records:", len(df))

    print("Total columns:", len(df.columns))

    print("Negative ADR values:", (df["adr"] < 0).sum())

    print("Negative lead time values:",
          (df["lead_time"] < 0).sum())

    print("Invalid cancellation values:",
          (~df["is_canceled"].isin([0, 1])).sum())

    print("Zero-guest reservations:",
          df["zero_guest_flag"].sum())

    print("Total missing values:",
          df.isnull().sum().sum())


# 5. Save the dataset
def save_data(df, file_path):

    df.to_csv(file_path, index=False)

    print(f"\nDataset saved to: {file_path}")


# 6. Feature engineering
def feature_engineering(df):

    df = df.copy()

    print("\n========== Feature Engineering ==========")

    # Create total guests
    df["total_guests"] = (
        df["adults"] +
        df["children"] +
        df["babies"]
    )

    # Create total nights
    df["total_nights"] = (
        df["stays_in_weekend_nights"] +
        df["stays_in_week_nights"]
    )

    # Define month mapping
    month_mapping = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12
    }

    # Convert month names to numbers
    month_numbers = df["arrival_date_month"].map(month_mapping)

    # Create arrival date
    df["arrival_date"] = pd.to_datetime({
        "year": df["arrival_date_year"],
        "month": month_numbers,
        "day": df["arrival_date_day_of_month"]
    }, errors="coerce")

    # Create estimated booking date
    df["booking_date"] = (
        df["arrival_date"] -
        pd.to_timedelta(df["lead_time"], unit="D")
    )

    # Create human-readable booking status
    df["booking_status"] = df["is_canceled"].map({
        0: "Not Canceled",
        1: "Canceled"
    })

    df["booking_status"] = df["booking_status"].astype("category")

    # Create lead time categories
    df["lead_time_group"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, np.inf],
        labels=[
            "0-7 days",
            "8-30 days",
            "31-90 days",
            "91+ days"
        ]
    )

    # Define newly created features
    new_features = [
        "total_guests",
        "total_nights",
        "arrival_date",
        "booking_date",
        "booking_status",
        "lead_time_group"
    ]

    # Display newly created features
    print("\nNew Features:")
    print(df[new_features].head().to_string())

    # Validate new features
    print("\nMissing values in new features:")
    print(df[new_features].isnull().sum())

    print("\nLead Time Group Distribution:")
    print(df["lead_time_group"].value_counts(sort=False))

    print("\nBooking Status Distribution:")
    print(df["booking_status"].value_counts())

    print("\nDataset shape after feature engineering:")
    print(df.shape)

    print("\nFeature engineering completed successfully!")

    return df