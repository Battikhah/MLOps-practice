# Data transformation flow

```mermaid
flowchart TD
    A[Raw taxi trip files]
    B[Make hourly demand<br/>Filter trips, count pickups by zone and hour,<br/>and fill missing hours with zero]
    C[Add features and target<br/>Use time and past demand to predict<br/>the next hour's pickups]
    D[Sort hours and split the data]

    A --> B --> C --> D

    D --> M[Train<br/>first 70%]
    D --> N[Validation<br/>next 15%]
    D --> O[Test<br/>last 15%]

    M --> P[Scale based on training data]
    P --> Q[Scale existing train set]
    P --> R[Scale existing validation set]
    P --> S[Scale existing test set]

    N --> P
    O --> P
```

## Feature and target definition

Each row is one pickup zone for one hour. The input fields are `zone_id`, the current pickup count, calendar fields, and recent demand history:

`zone_id`, `pickup_count`, `hour`, `day_of_week`, `is_weekend`, `previous_hour_demand`, `demand_24h_ago`, `rolling_3h_mean`, and `rolling_24h_mean`.

The target is the same zone's pickup count in the next hour. Demand-history features only use earlier hours, so the model cannot see the value it is trying to predict.

## Split boundaries

The split uses the hours left after feature creation. Every zone from the same hour stays in one split, so later data cannot leak into training. The current date range is January through May 2026; files outside it are ignored.
