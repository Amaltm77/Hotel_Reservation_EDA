import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from calendar import month_name


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Hotel Reservation EDA",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CONFIGURATION
# ==================================================

DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "hotel_bookings_processed.csv"
)

STATUS_COLORS = {
    "Not Canceled": "#0F766E",
    "Canceled": "#B84A36"
}

HOTEL_COLORS = {
    "City Hotel": "#2563eb",
    "Resort Hotel": "#0F766E"
}

LEAD_TIME_ORDER = [
    "0-7 days",
    "8-30 days",
    "31-90 days",
    "91+ days"
]


# ==================================================
# 3. LOAD DATA
# ==================================================

@st.cache_data
def load_dataset(file_path, modified_time):

    df = pd.read_csv(
        file_path,
        parse_dates=[
            "arrival_date",
            "booking_date",
            "reservation_status_date"
        ]
    )

    return df


if not DATA_PATH.exists():

    st.error(
        "Processed dataset not found. "
        "Run python main.py first."
    )

    st.stop()


df = load_dataset(
    str(DATA_PATH),
    DATA_PATH.stat().st_mtime
)


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def cancellation_summary(data, column):

    summary = data.groupby(
        column,
        observed=True
    ).agg(
        total_bookings=("is_canceled", "count"),
        canceled_bookings=("is_canceled", "sum"),
        cancellation_rate=("is_canceled", "mean")
    ).reset_index()

    summary["cancellation_rate"] *= 100

    return summary


def display_chart(fig):

    title = fig.layout.title.text
    fig.update_layout(
        title=None,
        margin=dict(l=12, r=12, t=12, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.2),
        legend_title_text=""
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)

    with st.container(border=True):
        if title:
            st.markdown(f"**{title}**")
        st.plotly_chart(fig, width="stretch", theme="streamlit",
                        config={"displaylogo": False})


def cancellation_chart(
    data, column, title, x_label, category_order=None
):

    summary = cancellation_summary(data, column)

    category_orders = {}

    if category_order is not None:
        category_orders[column] = category_order

    fig = px.bar(
        summary,
        x=column,
        y="cancellation_rate",
        color=column,
        text_auto=".2f",
        category_orders=category_orders,
        hover_data=[
            "total_bookings",
            "canceled_bookings"
        ],
        title=title,
        labels={
            column: x_label,
            "cancellation_rate": "Cancellation Rate (%)",
            "total_bookings": "Total Reservations",
            "canceled_bookings": "Canceled Reservations"
        }
    )

    fig.update_layout(showlegend=False)

    fig.update_yaxes(range=[0, 105])

    fig.update_traces(
        texttemplate="%{y:.2f}%",
        textposition="outside"
    )

    return fig


# ==================================================
# 5. DASHBOARD HEADER
# ==================================================

st.title("Hotel reservation analytics")
first_arrival = df["arrival_date"].min()
last_arrival = df["arrival_date"].max()
st.caption(f"Scheduled arrivals · {first_arrival:%b %Y} – {last_arrival:%b %Y} · Full dataset")


# ==================================================
# 6. SIDEBAR FILTERS
# ==================================================

st.sidebar.header("Reservation filters")

st.sidebar.caption(
    "Leave a selection empty to include all values."
)


selected_hotels = st.sidebar.multiselect(
    "Hotel Type",
    options=sorted(df["hotel"].unique())
)


selected_years = st.sidebar.multiselect(
    "Arrival Year",
    options=sorted(df["arrival_date_year"].unique())
)


available_months = [
    month for month in list(month_name)[1:]
    if month in df["arrival_date_month"].unique()
]

selected_months = st.sidebar.multiselect(
    "Arrival Month",
    options=available_months
)


selected_segments = st.sidebar.multiselect(
    "Market Segment",
    options=sorted(df["market_segment"].unique())
)


selected_status = st.sidebar.multiselect(
    "Booking Status",
    options=sorted(df["booking_status"].unique())
)


selected_deposits = st.sidebar.multiselect(
    "Deposit Type",
    options=sorted(df["deposit_type"].unique())
)


selected_customers = st.sidebar.multiselect(
    "Customer Type",
    options=sorted(df["customer_type"].unique())
)


lead_time_range = st.sidebar.slider(
    "Lead Time Range (Days)",
    min_value=int(df["lead_time"].min()),
    max_value=int(df["lead_time"].max()),
    value=(
        int(df["lead_time"].min()),
        int(df["lead_time"].max())
    )
)


# ==================================================
# 7. APPLY FILTERS
# ==================================================

filtered_df = df.copy()


filters = {
    "hotel": selected_hotels,
    "arrival_date_year": selected_years,
    "arrival_date_month": selected_months,
    "market_segment": selected_segments,
    "booking_status": selected_status,
    "deposit_type": selected_deposits,
    "customer_type": selected_customers
}


for column, selected_values in filters.items():

    if selected_values:

        filtered_df = filtered_df[
            filtered_df[column].isin(selected_values)
        ]


filtered_df = filtered_df[
    filtered_df["lead_time"].between(
        lead_time_range[0],
        lead_time_range[1]
    )
]


st.sidebar.divider()

st.sidebar.metric(
    "Matching Reservations",
    f"{len(filtered_df):,}"
)

st.sidebar.caption(
    f"Original dataset: {len(df):,} records"
)


if filtered_df.empty:

    st.warning(
        "No reservations match the selected filters. "
        "Please change your selections."
    )

    st.stop()


if selected_status:

    st.info(
        "Booking status filtering changes the denominator "
        "of cancellation rates. Clear this filter to compare "
        "overall cancellation behavior."
    )


# ==================================================
# 8. KEY PERFORMANCE INDICATORS
# ==================================================

total_bookings = len(filtered_df)

canceled_bookings = int(
    filtered_df["is_canceled"].sum()
)

non_canceled_bookings = (
    total_bookings - canceled_bookings
)

cancellation_rate = (
    filtered_df["is_canceled"].mean() * 100
)

average_adr = filtered_df["adr"].mean()

average_lead_time = filtered_df["lead_time"].mean()


st.subheader("Booking summary")

col1, col2, col3, col4, col5 = st.columns(5)


col1.metric(
    "Total Reservations",
    f"{total_bookings:,}", border=True
)

col2.metric(
    "Canceled",
    f"{canceled_bookings:,}", border=True
)

col3.metric(
    "Not Canceled",
    f"{non_canceled_bookings:,}", border=True
)

col4.metric(
    "Cancellation Rate",
    f"{cancellation_rate:.2f}%", border=True
)

col5.metric(
    "Average ADR",
    f"{average_adr:.2f}" if pd.notna(average_adr)
    else "N/A", border=True, help="Average daily rate for the selected reservations."
)




# ==================================================
# 9. DASHBOARD TABS
# ==================================================

(
    overview_tab,
    cancellation_tab,
    customer_tab,
    pricing_tab,
    correlation_tab,
    data_tab,
    insights_tab
) = st.tabs([
    "Overview",
    "Cancellation Analysis",
    "Customer Analysis",
    "Pricing Analysis",
    "Correlation",
    "Dataset Explorer",
    "Business Insights"
])


# ==================================================
# 10. OVERVIEW TAB
# ==================================================

with overview_tab:

    st.header("Reservation Overview")

    col1, col2 = st.columns(2)

    # Booking status distribution

    with col1:

        status_counts = (
            filtered_df["booking_status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = [
            "booking_status",
            "total_bookings"
        ]

        fig = px.pie(
            status_counts,
            names="booking_status",
            values="total_bookings",
            hole=0.62,
            color="booking_status",
            color_discrete_map=STATUS_COLORS,
            title="Booking Status Distribution"
        )

        display_chart(fig)


    # Hotel type distribution

    with col2:

        hotel_counts = (
            filtered_df["hotel"]
            .value_counts()
            .reset_index()
        )

        hotel_counts.columns = [
            "hotel",
            "total_bookings"
        ]

        fig = px.bar(
            hotel_counts,
            x="hotel",
            y="total_bookings",
            color="hotel",
            color_discrete_map=HOTEL_COLORS,
            text_auto=True,
            title="Reservations by Hotel Type",
            labels={
                "hotel": "Hotel Type",
                "total_bookings": "Reservations"
            }
        )

        fig.update_layout(showlegend=False)
        display_chart(fig)


    # Monthly scheduled arrival trends

    monthly_data = filtered_df.groupby(
        [
            pd.Grouper(
                key="arrival_date",
                freq="MS"
            ),
            "hotel"
        ],
        observed=True
    ).size().reset_index(name="total_bookings")

    monthly_data = monthly_data.sort_values(
        "arrival_date"
    )

    fig = px.line(
        monthly_data,
        x="arrival_date",
        y="total_bookings",
        color="hotel",
        color_discrete_map=HOTEL_COLORS,
        markers=True,
        title="Monthly Scheduled Arrival Trends",
        labels={
            "arrival_date": "Arrival Month",
            "total_bookings": "Reservations",
            "hotel": "Hotel Type"
        }
    )

    display_chart(fig)

    st.caption(
        "Scheduled arrival counts include canceled "
        "reservations and do not represent actual occupancy."
    )


    # Yearly reservation distribution

    yearly_data = (
        filtered_df.groupby("arrival_date_year")
        .size()
        .reset_index(name="total_bookings")
    )

    fig = px.bar(
        yearly_data,
        x="arrival_date_year",
        y="total_bookings",
        text_auto=True,
        title="Yearly Reservation Distribution",
        labels={
            "arrival_date_year": "Arrival Year",
            "total_bookings": "Reservations"
        }
    )

    fig.update_xaxes(type="category")

    display_chart(fig)


# ==================================================
# 11. CANCELLATION ANALYSIS TAB
# ==================================================

with cancellation_tab:

    st.header("Cancellation Analysis")

    col1, col2 = st.columns(2)

    with col1:

        fig = cancellation_chart(
            filtered_df,
            "hotel",
            "Cancellation Rate by Hotel Type",
            "Hotel Type"
        )

        display_chart(fig)


    with col2:

        fig = cancellation_chart(
            filtered_df,
            "lead_time_group",
            "Cancellation Rate by Lead Time",
            "Lead Time Group",
            LEAD_TIME_ORDER
        )

        display_chart(fig)


    col1, col2 = st.columns(2)

    with col1:

        fig = cancellation_chart(
            filtered_df,
            "market_segment",
            "Cancellation Rate by Market Segment",
            "Market Segment"
        )

        display_chart(fig)


    with col2:

        fig = cancellation_chart(
            filtered_df,
            "deposit_type",
            "Cancellation Rate by Deposit Type",
            "Deposit Type"
        )

        display_chart(fig)


    # Lead time distribution

    fig = px.histogram(
        filtered_df,
        x="lead_time",
        color="booking_status",
        color_discrete_map=STATUS_COLORS,
        nbins=40,
        barmode="overlay",
        opacity=0.65,
        title="Lead Time Distribution by Booking Status",
        labels={
            "lead_time": "Lead Time (Days)",
            "booking_status": "Booking Status"
        }
    )

    display_chart(fig)


    # Special requests analysis

    fig = cancellation_chart(
        filtered_df,
        "total_of_special_requests",
        "Cancellation Rate by Special Requests",
        "Number of Special Requests"
    )

    fig.update_xaxes(type="category")

    display_chart(fig)

    st.caption(
        "Hover over each bar to see its reservation count. "
        "Small categories may produce misleading percentages."
    )


# ==================================================
# 12. CUSTOMER ANALYSIS TAB
# ==================================================

with customer_tab:

    st.header("Customer Analysis")

    col1, col2 = st.columns(2)

    # Repeat guest analysis

    with col1:

        guest_data = filtered_df.copy()

        guest_data["guest_type"] = (
            guest_data["is_repeated_guest"].map({
                0: "Non-repeat Guest",
                1: "Repeat Guest"
            })
        )

        fig = cancellation_chart(
            guest_data,
            "guest_type",
            "Cancellation Rate by Guest Type",
            "Guest Type"
        )

        display_chart(fig)


    # Customer type distribution

    with col2:

        customer_counts = (
            filtered_df["customer_type"]
            .value_counts()
            .reset_index()
        )

        customer_counts.columns = [
            "customer_type",
            "total_bookings"
        ]

        fig = px.pie(
            customer_counts,
            names="customer_type",
            values="total_bookings",
            hole=0.4,
            title="Customer Type Distribution"
        )

        display_chart(fig)


    # Top 10 countries

    known_countries = filtered_df[
        filtered_df["country"] != "Unknown"
    ]

    country_data = (
        known_countries["country"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    country_data.columns = [
        "country",
        "total_bookings"
    ]

    fig = px.bar(
        country_data,
        x="total_bookings",
        y="country",
        orientation="h",
        color="total_bookings",
        color_continuous_scale="Blues",
        text_auto=True,
        title="Top 10 Countries by Reservations",
        labels={
            "country": "Country Code",
            "total_bookings": "Reservations"
        }
    )

    fig.update_yaxes(
        categoryorder="total ascending"
    )

    display_chart(fig)


    # Guest count distribution

    valid_guests = filtered_df[
        filtered_df["total_guests"] > 0
    ]

    guest_counts = (
        valid_guests["total_guests"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    guest_counts.columns = [
        "total_guests",
        "total_bookings"
    ]

    fig = px.bar(
        guest_counts,
        x="total_guests",
        y="total_bookings",
        text_auto=True,
        title="Most Common Guest Counts per Reservation",
        labels={
            "total_guests": "Number of Guests",
            "total_bookings": "Reservations"
        }
    )

    fig.update_xaxes(type="category")

    display_chart(fig)

    st.caption(
        "Flagged zero-guest reservations are excluded "
        "from the guest count chart."
    )


# ==================================================
# 13. PRICING ANALYSIS TAB
# ==================================================

with pricing_tab:

    st.header("Pricing and Reservation Duration")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Median ADR",
        f"{filtered_df['adr'].median():.2f}"
        if filtered_df["adr"].notna().any()
        else "N/A"
    )

    col2.metric(
        "Average Reservation Duration",
        f"{filtered_df['total_nights'].mean():.2f} nights"
    )

    col3.metric(
        "Average Lead Time",
        f"{average_lead_time:.2f} days"
    )


    pricing_data = filtered_df.dropna(
        subset=["adr"]
    )


    if not pricing_data.empty:

        # ADR distribution

        adr_limit = pricing_data["adr"].quantile(0.99)

        visible_prices = pricing_data[
            pricing_data["adr"] <= adr_limit
        ]

        fig = px.histogram(
            visible_prices,
            x="adr",
            color="hotel",
            color_discrete_map=HOTEL_COLORS,
            nbins=40,
            barmode="overlay",
            opacity=0.65,
            title="ADR Distribution by Hotel Type",
            labels={
                "adr": "Average Daily Rate",
                "hotel": "Hotel Type"
            }
        )

        display_chart(fig)

        st.caption(
            "For readability, this histogram displays "
            "ADR values up to the filtered dataset's "
            "99th percentile. Higher values remain in "
            "the dataset and statistical calculations."
        )


        col1, col2 = st.columns(2)


        # Average ADR by hotel

        with col1:

            hotel_adr = (
                pricing_data.groupby("hotel")["adr"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                hotel_adr,
                x="hotel",
                y="adr",
                color="hotel",
                color_discrete_map=HOTEL_COLORS,
                text_auto=".2f",
                title="Average ADR by Hotel",
                labels={
                    "hotel": "Hotel Type",
                    "adr": "Average ADR"
                }
            )

            display_chart(fig)


        # Average ADR by room type

        with col2:

            room_adr = (
                pricing_data.groupby(
                    "reserved_room_type"
                )["adr"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                room_adr,
                x="reserved_room_type",
                y="adr",
                color="reserved_room_type",
                text_auto=".2f",
                title="Average ADR by Reserved Room Type",
                labels={
                    "reserved_room_type": "Room Type",
                    "adr": "Average ADR"
                }
            )

            fig.update_layout(showlegend=False)

            display_chart(fig)

    else:

        st.warning(
            "No valid ADR values are available "
            "for the selected reservations."
        )


    # Reservation duration distribution

    fig = px.histogram(
        filtered_df,
        x="total_nights",
        color="hotel",
        color_discrete_map=HOTEL_COLORS,
        nbins=40,
        barmode="overlay",
        opacity=0.65,
        title="Reservation Duration Distribution",
        labels={
            "total_nights": "Booked Nights",
            "hotel": "Hotel Type"
        }
    )

    display_chart(fig)


# ==================================================
# 14. CORRELATION ANALYSIS TAB
# ==================================================

with correlation_tab:

    st.header("Correlation Analysis")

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


    correlation_data = filtered_df[
        numerical_columns
    ].dropna()


    # Remove columns without variation

    valid_columns = [
        column for column in numerical_columns
        if correlation_data[column].nunique() > 1
    ]


    if len(correlation_data) >= 3 and len(valid_columns) >= 2:

        correlation_matrix = correlation_data[
            valid_columns
        ].corr()


        fig = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Hotel Reservation Correlation Heatmap"
        )

        fig.update_layout(height=700)

        display_chart(fig)


        if "is_canceled" in correlation_matrix.columns:

            cancellation_corr = (
                correlation_matrix["is_canceled"]
                .drop("is_canceled")
            )

            cancellation_corr = (
                cancellation_corr.sort_values(
                    key=lambda values: values.abs(),
                    ascending=False
                )
            )

            correlation_table = (
                cancellation_corr
                .reset_index()
            )

            correlation_table.columns = [
                "Feature",
                "Correlation"
            ]

            st.subheader(
                "Features Associated with Cancellation"
            )

            st.dataframe(
                correlation_table.round(4),
                width="stretch",
                hide_index=True
            )

        else:

            st.info(
                "Cancellation correlation is unavailable "
                "because all selected reservations have "
                "the same cancellation outcome."
            )

    else:

        st.warning(
            "Insufficient data or variation to "
            "calculate meaningful correlations."
        )


    st.info(
        "Correlation measures linear association, "
        "not causation. Some features may also be "
        "unavailable at the time of initial booking."
    )


# ==================================================
# 15. DATASET EXPLORER TAB
# ==================================================

with data_tab:

    st.header("Dataset Explorer")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Filtered Rows",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Total Columns",
        len(filtered_df.columns)
    )

    col3.metric(
        "Missing Values",
        int(filtered_df.isnull().sum().sum())
    )


    selected_columns = st.multiselect(
        "Select Columns to Display",
        options=filtered_df.columns.tolist(),
        default=[
            "hotel",
            "booking_status",
            "lead_time",
            "arrival_date",
            "total_guests",
            "total_nights",
            "adr",
            "market_segment"
        ]
    )


    if selected_columns:

        st.dataframe(
            filtered_df[selected_columns].head(1000),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Displaying up to 1,000 matching records. "
            "The download includes all matching records "
            "for the selected columns."
        )


        csv_data = filtered_df[
            selected_columns
        ].to_csv(index=False).encode("utf-8")


        st.download_button(
            label="Download Filtered Dataset",
            data=csv_data,
            file_name="filtered_hotel_bookings.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Select at least one column to view the data."
        )


    st.subheader("Descriptive Statistics")

    st.dataframe(
        filtered_df[
            [
                "lead_time",
                "adr",
                "total_guests",
                "total_nights"
            ]
        ].describe().round(2),
        width="stretch"
    )


# ==================================================
# 16. BUSINESS INSIGHTS TAB
# ==================================================

with insights_tab:

    st.header("Business Insights")

    st.caption(
        "These insights are calculated from the "
        "currently selected reservations."
    )


    st.subheader("1. Overall Cancellation Behavior")

    st.write(
        f"Out of {total_bookings:,} reservations, "
        f"{canceled_bookings:,} were canceled, "
        f"resulting in a cancellation rate of "
        f"{cancellation_rate:.2f}%."
    )


    st.subheader("2. Hotel Cancellation Performance")

    hotel_summary = cancellation_summary(
        filtered_df,
        "hotel"
    )

    st.dataframe(
        hotel_summary.round(2),
        width="stretch",
        hide_index=True
    )


    st.subheader("3. Lead Time and Cancellation")

    lead_summary = cancellation_summary(
        filtered_df,
        "lead_time_group"
    )

    st.dataframe(
        lead_summary.round(2),
        width="stretch",
        hide_index=True
    )


    st.subheader("4. Highest Cancellation Market Segment")

    market_summary = cancellation_summary(
        filtered_df,
        "market_segment"
    )

    # Avoid conclusions based on very small categories

    reliable_segments = market_summary[
        market_summary["total_bookings"] >= 30
    ]

    if not reliable_segments.empty:

        highest_segment = reliable_segments.loc[
            reliable_segments[
                "cancellation_rate"
            ].idxmax()
        ]

        st.write(
            f"{highest_segment['market_segment']} "
            f"has the highest observed cancellation rate "
            f"of {highest_segment['cancellation_rate']:.2f}%, "
            f"among segments with at least 30 reservations."
        )

    else:

        st.write(
            "No market segment has at least "
            "30 matching reservations."
        )


    st.subheader("5. Peak Scheduled Arrival Month")

    monthly_bookings = filtered_df.groupby(
        filtered_df["arrival_date"].dt.to_period("M")
    ).size()

    if not monthly_bookings.empty:

        peak_month = monthly_bookings.idxmax()

        st.write(
            f"The busiest scheduled arrival month is "
            f"{peak_month}, with "
            f"{monthly_bookings.max():,} reservations."
        )


    st.subheader("6. Data Quality and Limitations")

    st.markdown(
        """
        - Duplicate-looking reservations were retained
          because a unique reservation ID is unavailable.
        - Missing children counts were replaced with zero.
        - Missing countries were labeled Unknown.
        - Missing agent and company identifiers use zero
          as a placeholder.
        - Zero-guest reservations were flagged.
        - Negative ADR was treated as missing.
        - High ADR outliers were retained.
        - Scheduled arrivals do not represent actual
          hotel occupancy.
        - Statistical associations do not establish
          causal relationships.
        """
    )


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "Hotel Reservation Exploratory Data Analysis | "
    "Python • Pandas • NumPy • Plotly • Streamlit"
)