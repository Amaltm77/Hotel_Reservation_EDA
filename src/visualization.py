import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = Path("visualizations")

STATUS_ORDER = [
    "Not Canceled",
    "Canceled"
]

LEAD_TIME_ORDER = [
    "0-7 days",
    "8-30 days",
    "31-90 days",
    "91+ days"
]

sns.set_theme(style="whitegrid")


# ==================================================
# HELPER FUNCTIONS
# ==================================================

# Save Matplotlib and Seaborn charts
def save_plot(fig, filename):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Chart saved: {file_path}")


# Save interactive Plotly charts
def save_interactive_plot(fig, filename):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = OUTPUT_DIR / filename

    fig.write_html(
        str(file_path),
        include_plotlyjs=True
    )

    print(f"Interactive chart saved: {file_path}")


# Calculate cancellation rates for a category
def cancellation_summary(df, column):

    summary = df.groupby(
        column,
        observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    ).reset_index()

    summary["cancellation_rate"] *= 100

    return summary


# ==================================================
# 1. MATPLOTLIB VISUALIZATIONS
# ==================================================

def matplotlib_charts(df):

    print("\n========== Matplotlib Visualizations ==========")

    # ----------------------------------------------
    # Chart 1: Booking status distribution
    # ----------------------------------------------

    booking_counts = df["booking_status"].value_counts()

    booking_counts = booking_counts.reindex(STATUS_ORDER)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.pie(
        booking_counts.values,
        labels=booking_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#2ecc71", "#e74c3c"],
        explode=[0, 0.05]
    )

    ax.set_title("Hotel Booking Status Distribution")

    save_plot(
        fig,
        "01_booking_status_distribution.png"
    )


    # ----------------------------------------------
    # Chart 2: Lead time distribution
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df["lead_time"].dropna(),
        bins=40,
        color="steelblue",
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        df["lead_time"].mean(),
        color="red",
        linestyle="--",
        label="Mean"
    )

    ax.axvline(
        df["lead_time"].median(),
        color="green",
        linestyle="--",
        label="Median"
    )

    ax.set_title("Lead Time Distribution")
    ax.set_xlabel("Lead Time (Days)")
    ax.set_ylabel("Number of Reservations")

    ax.legend()

    save_plot(
        fig,
        "02_lead_time_distribution.png"
    )


    # ----------------------------------------------
    # Chart 3: Monthly reservation trends
    # ----------------------------------------------

    monthly_bookings = df.groupby(
        df["arrival_date"].dt.to_period("M")
    ).size()

    monthly_bookings.index = (
        monthly_bookings.index.to_timestamp()
    )

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        monthly_bookings.index,
        monthly_bookings.values,
        marker="o",
        color="royalblue",
        linewidth=2
    )

    ax.set_title("Monthly Scheduled Arrival Trends")
    ax.set_xlabel("Scheduled Arrival Month")
    ax.set_ylabel("Number of Reservations")

    fig.autofmt_xdate()

    save_plot(
        fig,
        "03_monthly_reservation_trends.png"
    )

    print("\nMatplotlib visualizations completed!")


# ==================================================
# 2. SEABORN VISUALIZATIONS
# ==================================================

def seaborn_charts(df):

    print("\n========== Seaborn Visualizations ==========")

    # ----------------------------------------------
    # Chart 4: Correlation heatmap
    # ----------------------------------------------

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

    correlation_data = df[numerical_columns].dropna()

    correlation_matrix = correlation_data.corr()

    fig, ax = plt.subplots(figsize=(15, 11))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Hotel Reservation Correlation Heatmap")

    save_plot(
        fig,
        "04_correlation_heatmap.png"
    )


    # ----------------------------------------------
    # Chart 5: Lead time vs booking status
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="booking_status",
        y="lead_time",
        order=STATUS_ORDER,
        hue="booking_status",
        hue_order=STATUS_ORDER,
        palette="Set2",
        legend=False,
        ax=ax
    )

    ax.set_title("Lead Time vs Booking Status")
    ax.set_xlabel("Booking Status")
    ax.set_ylabel("Lead Time (Days)")

    save_plot(
        fig,
        "05_lead_time_vs_booking_status.png"
    )


    # ----------------------------------------------
    # Chart 6: ADR vs booking status
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="booking_status",
        y="adr",
        order=STATUS_ORDER,
        hue="booking_status",
        hue_order=STATUS_ORDER,
        palette="Set2",
        showfliers=False,
        legend=False,
        ax=ax
    )

    ax.set_title(
        "ADR vs Booking Status (Outlier Markers Hidden)"
    )

    ax.set_xlabel("Booking Status")
    ax.set_ylabel("Average Daily Rate")

    save_plot(
        fig,
        "06_adr_vs_booking_status.png"
    )


    # ----------------------------------------------
    # Chart 7: Market segment vs booking status
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(13, 7))

    segment_order = (
        df["market_segment"].value_counts().index
    )

    sns.countplot(
        data=df,
        x="market_segment",
        hue="booking_status",
        order=segment_order,
        hue_order=STATUS_ORDER,
        palette=["#2ecc71", "#e74c3c"],
        ax=ax
    )

    ax.set_title("Booking Status by Market Segment")
    ax.set_xlabel("Market Segment")
    ax.set_ylabel("Number of Reservations")

    ax.tick_params(axis="x", rotation=35)

    ax.legend(title="Booking Status")

    save_plot(
        fig,
        "07_market_segment_booking_status.png"
    )

    print("\nSeaborn visualizations completed!")


# ==================================================
# 3. PLOTLY INTERACTIVE VISUALIZATIONS
# ==================================================

def plotly_charts(df):

    print("\n========== Plotly Visualizations ==========")

    # ----------------------------------------------
    # Chart 8: Interactive monthly reservation trends
    # ----------------------------------------------

    monthly_data = df.groupby(
        [
            df["arrival_date"].dt.to_period("M"),
            "hotel"
        ],
        observed=True
    ).size().reset_index(name="total_bookings")

    monthly_data["arrival_date"] = (
        monthly_data["arrival_date"].dt.to_timestamp()
    )

    monthly_data = monthly_data.sort_values(
        "arrival_date"
    )

    fig = px.line(
        monthly_data,
        x="arrival_date",
        y="total_bookings",
        color="hotel",
        markers=True,
        title="Monthly Reservation Trends by Hotel",
        labels={
            "arrival_date": "Scheduled Arrival Month",
            "total_bookings": "Total Reservations",
            "hotel": "Hotel Type"
        },
        template="plotly_white"
    )

    save_interactive_plot(
        fig,
        "08_interactive_monthly_trends.html"
    )


    # ----------------------------------------------
    # Chart 9: Cancellation rate by market segment
    # ----------------------------------------------

    market_data = cancellation_summary(
        df,
        "market_segment"
    )

    market_data = market_data.sort_values(
        "cancellation_rate",
        ascending=False
    )

    fig = px.bar(
        market_data,
        x="market_segment",
        y="cancellation_rate",
        color="cancellation_rate",
        color_continuous_scale="Reds",
        text_auto=".2f",
        hover_data=[
            "total_bookings",
            "canceled_bookings"
        ],
        title="Cancellation Rate by Market Segment",
        labels={
            "market_segment": "Market Segment",
            "cancellation_rate": "Cancellation Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_yaxes(range=[0, 105])

    save_interactive_plot(
        fig,
        "09_market_segment_cancellation.html"
    )


    # ----------------------------------------------
    # Chart 10: Cancellation rate by lead time
    # ----------------------------------------------

    lead_time_data = cancellation_summary(
        df,
        "lead_time_group"
    )

    fig = px.bar(
        lead_time_data,
        x="lead_time_group",
        y="cancellation_rate",
        color="lead_time_group",
        text_auto=".2f",
        category_orders={
            "lead_time_group": LEAD_TIME_ORDER
        },
        hover_data=[
            "total_bookings",
            "canceled_bookings"
        ],
        title="Cancellation Rate by Lead Time Group",
        labels={
            "lead_time_group": "Lead Time Group",
            "cancellation_rate": "Cancellation Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_yaxes(range=[0, 100])

    save_interactive_plot(
        fig,
        "10_lead_time_cancellation.html"
    )


    # ----------------------------------------------
    # Chart 11: Cancellation rate by hotel type
    # ----------------------------------------------

    hotel_data = cancellation_summary(
        df,
        "hotel"
    )

    fig = px.bar(
        hotel_data,
        x="hotel",
        y="cancellation_rate",
        color="hotel",
        text_auto=".2f",
        hover_data=[
            "total_bookings",
            "canceled_bookings"
        ],
        title="Cancellation Rate by Hotel Type",
        labels={
            "hotel": "Hotel Type",
            "cancellation_rate": "Cancellation Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_yaxes(range=[0, 100])

    save_interactive_plot(
        fig,
        "11_hotel_type_cancellation.html"
    )


    # ----------------------------------------------
    # Chart 12: Cancellation rate by deposit type
    # ----------------------------------------------

    deposit_data = cancellation_summary(
        df,
        "deposit_type"
    )

    fig = px.bar(
        deposit_data,
        x="deposit_type",
        y="cancellation_rate",
        color="deposit_type",
        text_auto=".2f",
        hover_data=[
            "total_bookings",
            "canceled_bookings"
        ],
        title="Cancellation Rate by Deposit Type",
        labels={
            "deposit_type": "Deposit Type",
            "cancellation_rate": "Cancellation Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_yaxes(range=[0, 105])

    save_interactive_plot(
        fig,
        "12_deposit_type_cancellation.html"
    )

    print("\nPlotly visualizations completed!")


# ==================================================
# 4. EXECUTE ALL VISUALIZATIONS
# ==================================================

def generate_visualizations(df):

    print("\n========== Data Visualization ==========")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    matplotlib_charts(df)

    seaborn_charts(df)

    plotly_charts(df)

    print("\nAll visualizations generated successfully!")

    print(f"Charts saved in: {OUTPUT_DIR.resolve()}")