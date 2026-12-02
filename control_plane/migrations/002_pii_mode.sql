-- Per-tenant PII handling (NULL = use the gateway default, GW_PII_MODE).
ALTER TABLE tenants
    ADD COLUMN pii_mode text CHECK (pii_mode IN ('off', 'no_cache', 'redact'));
