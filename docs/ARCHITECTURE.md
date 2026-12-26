# ModelSentinel architecture

```text
CSV / prediction clients
        │
        ▼
 FastAPI validation and inference ─── joblib model artifacts
        │
        ├── Repository interface ── local durable JSON (default)
        │                     └──── Snowflake connector (configured deployment)
        │
        ├── sklearn evaluation and statistical drift engine
        ├── rule-based investigations ── Snowflake Cortex AI (optional)
        ▼
 React dashboard via same-origin `/api` proxy
```

The browser only calls FastAPI. Credentials are read from backend environment variables. The local adapter is intended for a single development instance, not concurrent multi-worker production: its JSON writes are process-locked but not a distributed transaction store. Model artifacts remain on backend disk. `backend/database/schema.sql` contains the Snowflake canonical tables. Deployments should provision the database/schema before using the connector and should use a durable artifact store and tenant isolation for multi-organization production.

The demonstration uses generated, seeded data and labels its synthetic input shift. Input drift is not evidence of accuracy loss. Performance evaluation requires actual labels. The health score is a configurable-style heuristic composite in this MVP, not a formally validated reliability measure. Cortex is opt-in; deterministic rule-based diagnosis remains available when it is disabled or unavailable.
