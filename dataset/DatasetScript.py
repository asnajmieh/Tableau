from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    out_dir = Path("dataset")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Products (Pareto skew + varied margins for scatter quadrants)
    catalog = [
        ("PRD-001", "Pro Analytics Suite", "Software", "BI Tools", 45.0, 240.0, 0.24),
        ("PRD-002", "Cloud Sync Connector", "Software", "Integrations", 30.0, 160.0, 0.19),
        ("PRD-003", "Enterprise Data Pack", "Software", "BI Tools", 80.0, 390.0, 0.16),
        ("PRD-004", "Ergonomic Standing Desk", "Furniture", "Desks", 260.0, 520.0, 0.12),
        ("PRD-005", "Mesh Task Chair", "Furniture", "Seating", 150.0, 310.0, 0.11),
        ("PRD-006", "Acoustic Desk Divider", "Furniture", "Panels", 65.0, 125.0, 0.08),
        ("PRD-007", "Monitor Arm Dual", "Furniture", "Accessories", 48.0, 110.0, 0.07),
        ("PRD-008", "USB-C Dock Station", "Technology", "Hardware", 95.0, 185.0, 0.09),
        ("PRD-009", "Noise-Canceling Headset", "Technology", "Audio", 75.0, 150.0, 0.06),
        ("PRD-010", "4K Webcam Pro", "Technology", "Video", 55.0, 105.0, 0.04),
        ("PRD-011", "Archival Paper Case", "Office Supplies", "Paper", 22.0, 34.0, 0.03),
        ("PRD-012", "Thermal Label Printer", "Office Supplies", "Printers", 68.0, 96.0, 0.03),
        ("PRD-013", "Security Key Pack", "Technology", "Security", 18.0, 42.0, 0.02),
        ("PRD-014", "Cable Management Kit", "Office Supplies", "Organization", 8.0, 19.0, 0.02),
    ]
    products = pd.DataFrame(
        catalog,
        columns=[
            "product_id",
            "product_name",
            "category",
            "sub_category",
            "unit_cost",
            "list_price",
            "base_weight",
        ],
    )
    weights = products["base_weight"].to_numpy()
    weights = weights / weights.sum()

    # 2. Locations & Customers across 24 months (2024-01-01 to 2025-12-31)
    locations = [
        ("United States", "California", "San Francisco", "94107", "West"),
        ("United States", "California", "Los Angeles", "90012", "West"),
        ("United States", "New York", "New York", "10001", "East"),
        ("United States", "Texas", "Austin", "78701", "Central"),
        ("United States", "Illinois", "Chicago", "60601", "Central"),
        ("Germany", "Baden-Württemberg", "Stuttgart", "70173", "South"),
        ("Germany", "Bavaria", "Munich", "80331", "South"),
        ("Germany", "Berlin", "Berlin", "10115", "North/East"),
        ("Germany", "Hamburg", "Hamburg", "20095", "North/East"),
    ]
    segments = ["Consumer", "Corporate", "Home Office"]
    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2025-12-31")
    total_days = (end_date - start_date).days

    n_customers = 600
    acq_offsets = rng.integers(0, total_days - 30, size=n_customers)
    acq_dates = [start_date + pd.Timedelta(days=int(d)) for d in acq_offsets]
    loc_idx = rng.integers(0, len(locations), size=n_customers)

    customers = pd.DataFrame({
        "customer_id": [f"CUST-{i+1:04d}" for i in range(n_customers)],
        "acquisition_date": [d.strftime("%Y-%m-%d") for d in acq_dates],
        "segment": rng.choice(segments, size=n_customers, p=[0.52, 0.30, 0.18]),
        "country": [locations[i][0] for i in loc_idx],
        "state": [locations[i][1] for i in loc_idx],
        "city": [locations[i][2] for i in loc_idx],
        "postal_code": [locations[i][3] for i in loc_idx],
        "region": [locations[i][4] for i in loc_idx],
    })

    # 3. Orders with seasonality, repeat cohorts, funnel stages, and anomalies
    all_days = pd.date_range(start_date, end_date, freq="D")
    day_of_year = all_days.dayofyear.to_numpy()
    # Annual wave + Q4 boost
    seasonal_factor = 1.0 + 0.35 * np.sin(2 * np.pi * (day_of_year - 250) / 365.0)
    seasonal_factor = np.where(all_days.month.isin([11, 12]), seasonal_factor * 1.35, seasonal_factor)
    day_probs = seasonal_factor / seasonal_factor.sum()

    order_rows = []
    order_counter = 1
    anomaly_dates = {
        pd.Timestamp("2024-07-18"): 2.6,
        pd.Timestamp("2025-02-11"): 0.2,
        pd.Timestamp("2025-09-24"): 2.4,
    }

    for cust_idx, cust in customers.iterrows():
        acq_dt = acq_dates[cust_idx]
        # Repeat purchase propensity creates cohorts over time
        n_orders = int(rng.choice([1, 2, 3, 4, 5], p=[0.52, 0.22, 0.13, 0.08, 0.05]))
        eligible_mask = all_days >= acq_dt
        eligible_days = all_days[eligible_mask]
        eligible_probs = day_probs[eligible_mask]
        eligible_probs = eligible_probs / eligible_probs.sum()

        chosen_dates = rng.choice(eligible_days, size=n_orders, replace=True, p=eligible_probs)
        for dt in chosen_dates:
            dt_ts = pd.Timestamp(dt)
            repeat_burst = int(anomaly_dates.get(dt_ts, 1.0)) if rng.random() < 0.35 else 1
            for _ in range(repeat_burst):
                prod = products.iloc[int(rng.choice(len(products), p=weights))]
                qty = int(rng.integers(1, 6))
                discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.60, 0.20, 0.15, 0.05]))
                unit_price = round(float(prod["list_price"]) * (1.0 - discount_pct), 2)
                revenue = round(unit_price * qty, 2)
                cost = round(float(prod["unit_cost"]) * qty, 2)
                status = str(rng.choice(["Completed", "Returned", "Cancelled"], p=[0.88, 0.07, 0.05]))
                stage = "Completed Order" if status == "Completed" else status

                order_rows.append({
                    "order_id": f"ORD-{order_counter:06d}",
                    "customer_id": cust["customer_id"],
                    "product_id": prod["product_id"],
                    "order_date": dt_ts.strftime("%Y-%m-%d"),
                    "quantity": qty,
                    "unit_price": unit_price,
                    "discount_pct": discount_pct,
                    "revenue": revenue,
                    "cost": cost,
                    "funnel_stage": stage,
                    "order_status": status,
                })
                order_counter += 1

    orders = pd.DataFrame(order_rows)

    customers.drop(columns=[], inplace=True)
    products_out = products.drop(columns=["base_weight"])

    customers.to_csv(out_dir / "customers.csv", index=False)
    products_out.to_csv(out_dir / "products.csv", index=False)
    orders.to_csv(out_dir / "orders.csv", index=False)

    print(f"Generated {len(customers)} customers, {len(products_out)} products, {len(orders)} orders in {out_dir}/")


if __name__ == "__main__":
    main()
