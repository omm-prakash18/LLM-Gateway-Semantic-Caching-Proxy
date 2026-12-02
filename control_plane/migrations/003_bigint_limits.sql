-- Token limits for large tenants exceed 32-bit integers (2.1 billion tokens/min).
ALTER TABLE tenants
    ALTER COLUMN rpm TYPE bigint,
    ALTER COLUMN tpm TYPE bigint,
    ALTER COLUMN burst_requests TYPE bigint,
    ALTER COLUMN burst_tokens TYPE bigint;
