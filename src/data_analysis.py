import pandas as pd
import numpy as np


# 1. Overall booking analysis
def booking_analysis(df):

    print("\n========== Overall Booking Analysis ==========")

    total_bookings = len(df)
    canceled_bookings = df["is_canceled"].sum()
    non_canceled_bookings = total_bookings - canceled_bookings
    cancellation_rate = df["is_canceled"].mean() * 100

    print("Total bookings:", total_bookings)
    print("Canceled bookings:", canceled_bookings)
    print("Non-canceled bookings:", non_canceled_bookings)
    print(f"Cancellation rate: {cancellation_rate:.2f}%")


# 2. Hotel type analysis
def hotel_analysis(df):

    print("\n========== Hotel Type Analysis ==========")

    hotel_summary = df.groupby("hotel", observed=True).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean"),
        average_adr=("adr", "mean"),
        average_nights=("total_nights", "mean")
    )

    hotel_summary["cancellation_rate"] *= 100

    print(hotel_summary.round(2).to_string())


# 3. Lead time analysis
def lead_time_analysis(df):

    print("\n========== Lead Time Analysis ==========")

    lead_time_summary = df.groupby(
        "lead_time_group", observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    )

    lead_time_summary["cancellation_rate"] *= 100

    print(lead_time_summary.round(2).to_string())

    print("\nAverage lead time by booking status:")

    print(
        df.groupby("booking_status", observed=True)
        ["lead_time"].mean().round(2)
    )


# 4. Market segment analysis
def market_segment_analysis(df):

    print("\n========== Market Segment Analysis ==========")

    market_summary = df.groupby(
        "market_segment", observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    )

    market_summary["cancellation_rate"] *= 100

    market_summary = market_summary.sort_values(
        by="total_bookings",
        ascending=False
    )

    print(market_summary.round(2).to_string())


# 5. Repeat guest analysis
def repeat_guest_analysis(df):

    print("\n========== Repeat Guest Analysis ==========")

    guest_summary = df.groupby("is_repeated_guest").agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    )

    guest_summary["cancellation_rate"] *= 100

    guest_summary = guest_summary.rename(index={
        0: "Non-repeat Guest",
        1: "Repeat Guest"
    })

    print(guest_summary.round(2).to_string())


# 6. Deposit type analysis
def deposit_analysis(df):

    print("\n========== Deposit Type Analysis ==========")

    deposit_summary = df.groupby(
        "deposit_type", observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    )

    deposit_summary["cancellation_rate"] *= 100

    print(deposit_summary.round(2).to_string())


# 7. Customer type analysis
def customer_analysis(df):

    print("\n========== Customer Type Analysis ==========")

    customer_summary = df.groupby(
        "customer_type", observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean"),
        average_adr=("adr", "mean")
    )

    customer_summary["cancellation_rate"] *= 100

    print(customer_summary.round(2).to_string())


# 8. Country analysis
def country_analysis(df):

    print("\n========== Country Analysis ==========")

    # Exclude unknown countries from country ranking
    known_countries = df[df["country"] != "Unknown"]

    top_countries = known_countries["country"].value_counts().head(10)

    print("\nTop 10 countries by number of reservations:")
    print(top_countries)

    print("\nReservations with unknown country:")
    print((df["country"] == "Unknown").sum())


# 9. Time-based analysis
def time_analysis(df):

    print("\n========== Yearly Reservation Analysis ==========")

    yearly_bookings = df.groupby("arrival_date_year").size()

    print(yearly_bookings)

    print("\n========== Monthly Reservation Analysis ==========")

    monthly_bookings = df.groupby(
        df["arrival_date"].dt.to_period("M")
    ).size()

    print(monthly_bookings)

    print("\nPeak reservation month:")
    print(monthly_bookings.idxmax())

    print("Number of reservations:", monthly_bookings.max())

    # Analyze estimated booking dates
    print("\n========== Monthly Booking Date Analysis ==========")

    monthly_booking_dates = df.groupby(
        df["booking_date"].dt.to_period("M")
    ).size()

    print(monthly_booking_dates)


# 10. Pricing analysis
def pricing_analysis(df):

    print("\n========== Pricing Analysis ==========")

    print(f"Average ADR: {df['adr'].mean():.2f}")
    print(f"Median ADR: {df['adr'].median():.2f}")
    print(f"Minimum ADR: {df['adr'].min():.2f}")
    print(f"Maximum ADR: {df['adr'].max():.2f}")

    print("\nAverage ADR by hotel:")

    print(
        df.groupby("hotel", observed=True)
        ["adr"].mean().round(2)
    )

    print("\nAverage ADR by booking status:")

    print(
        df.groupby("booking_status", observed=True)
        ["adr"].mean().round(2)
    )

    print("\nAverage ADR by reserved room type:")

    print(
        df.groupby("reserved_room_type", observed=True)
        ["adr"].mean().round(2)
    )


# 11. Guest and reservation duration analysis
def stay_analysis(df):

    print("\n========== Guest and Stay Analysis ==========")

    # Exclude flagged zero-guest records for guest analysis
    valid_guest_bookings = df[~df["zero_guest_flag"]]

    print(
        f"Average guests per valid reservation: "
        f"{valid_guest_bookings['total_guests'].mean():.2f}"
    )

    print(
        f"Average reservation duration: "
        f"{df['total_nights'].mean():.2f} nights"
    )

    print(
        "Maximum reservation duration:",
        df["total_nights"].max()
    )

    print("\nGuest count distribution (Top 10):")

    print(
        valid_guest_bookings["total_guests"]
        .value_counts().head(10)
    )

    print("\nAverage reservation duration by hotel:")

    print(
        df.groupby("hotel", observed=True)
        ["total_nights"].mean().round(2)
    )

    print("\nZero-night reservations:")

    print((df["total_nights"] == 0).sum())


# 12. Special requests analysis
def special_requests_analysis(df):

    print("\n========== Special Requests Analysis ==========")

    request_summary = df.groupby(
        "total_of_special_requests"
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    )

    request_summary["cancellation_rate"] *= 100

    print(request_summary.round(2).to_string())


# 13. Descriptive statistical analysis using Pandas
def descriptive_analysis(df):

    print("\n========== Descriptive Statistical Analysis ==========")

    numerical_columns = [
        "lead_time",
        "adr",
        "total_guests",
        "total_nights",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "booking_changes",
        "days_in_waiting_list",
        "total_of_special_requests"
    ]

    print(
        df[numerical_columns]
        .describe()
        .round(2)
        .to_string()
    )


# 14. Execute all Pandas analysis functions
def pandas_analysis(df):

    print("\n========== Pandas Data Analysis ==========")

    booking_analysis(df)
    hotel_analysis(df)
    lead_time_analysis(df)
    market_segment_analysis(df)
    repeat_guest_analysis(df)
    deposit_analysis(df)
    customer_analysis(df)
    country_analysis(df)
    time_analysis(df)
    pricing_analysis(df)
    stay_analysis(df)
    special_requests_analysis(df)
    descriptive_analysis(df)

    print("\nPandas analysis completed successfully!")


# ==================================================
# NUMPY STATISTICAL ANALYSIS
# ==================================================


# 15. Calculate descriptive statistics using NumPy
def numpy_statistics(df):

    print("\n========== NumPy Statistical Analysis ==========")

    numerical_columns = [
        "lead_time",
        "adr",
        "total_guests",
        "total_nights",
        "total_of_special_requests"
    ]

    statistics = []

    for column in numerical_columns:

        # Remove missing values and convert to NumPy array
        values = df[column].dropna().to_numpy(dtype=float)

        # Calculate statistical measures
        statistics.append({
            "Feature": column,
            "Count": len(values),
            "Mean": np.mean(values),
            "Median": np.median(values),
            "Variance": np.var(values, ddof=1),
            "Std Dev": np.std(values, ddof=1),
            "Minimum": np.min(values),
            "Maximum": np.max(values),
            "Q1": np.percentile(values, 25),
            "Q3": np.percentile(values, 75),
            "IQR": (
                np.percentile(values, 75) -
                np.percentile(values, 25)
            )
        })

    statistics_df = pd.DataFrame(statistics)

    print(statistics_df.round(2).to_string(index=False))


# 16. Percentile analysis
def percentile_analysis(df):

    print("\n========== Percentile Analysis ==========")

    numerical_columns = [
        "lead_time",
        "adr",
        "total_nights"
    ]

    percentiles = [10, 25, 50, 75, 90, 95, 99]

    for column in numerical_columns:

        values = df[column].dropna().to_numpy(dtype=float)

        print(f"\nPercentiles for {column}:")

        for percentile in percentiles:

            result = np.percentile(values, percentile)

            print(f"{percentile}th percentile: {result:.2f}")


# 17. Correlation analysis using NumPy
def correlation_analysis(df):

    print("\n========== NumPy Correlation Analysis ==========")

    numerical_columns = [
        "is_canceled",
        "lead_time",
        "adr",
        "total_guests",
        "total_nights",
        "is_repeated_guest",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "booking_changes",
        "days_in_waiting_list",
        "required_car_parking_spaces",
        "total_of_special_requests"
    ]

    # Remove rows with missing values in selected columns
    correlation_data = df[numerical_columns].dropna()

    # Convert DataFrame to NumPy array
    numerical_data = correlation_data.to_numpy(dtype=float)

    # Calculate Pearson correlation matrix
    correlation_matrix = np.corrcoef(
        numerical_data,
        rowvar=False
    )

    # Convert correlation matrix into DataFrame
    correlation_df = pd.DataFrame(
        correlation_matrix,
        index=numerical_columns,
        columns=numerical_columns
    )

    print("\nCorrelation matrix:")
    print(correlation_df.round(2).to_string())

    # Identify correlations with cancellation
    cancellation_correlation = (
        correlation_df["is_canceled"]
        .drop("is_canceled")
    )

    # Sort by absolute correlation strength
    cancellation_correlation = (
        cancellation_correlation.sort_values(
            key=lambda values: values.abs(),
            ascending=False
        )
    )

    print("\nFeatures correlated with cancellation:")

    print(cancellation_correlation.round(4))


# 18. Compare canceled and non-canceled reservations
def cancellation_comparison(df):

    print("\n========== Cancellation Comparison ==========")

    canceled = df[df["is_canceled"] == 1]
    non_canceled = df[df["is_canceled"] == 0]

    numerical_columns = [
        "lead_time",
        "adr",
        "total_guests",
        "total_nights",
        "total_of_special_requests"
    ]

    comparison = []

    for column in numerical_columns:

        canceled_values = (
            canceled[column].dropna().to_numpy(dtype=float)
        )

        non_canceled_values = (
            non_canceled[column].dropna().to_numpy(dtype=float)
        )

        comparison.append({
            "Feature": column,
            "Canceled Mean": np.mean(canceled_values),
            "Non-Canceled Mean": np.mean(non_canceled_values),
            "Difference": (
                np.mean(canceled_values) -
                np.mean(non_canceled_values)
            )
        })

    comparison_df = pd.DataFrame(comparison)

    print(comparison_df.round(2).to_string(index=False))


# 19. Execute all NumPy analysis functions
def numpy_analysis(df):

    print("\n========== NumPy Data Analysis ==========")

    numpy_statistics(df)
    percentile_analysis(df)
    correlation_analysis(df)
    cancellation_comparison(df)

    print("\nNumPy analysis completed successfully!")