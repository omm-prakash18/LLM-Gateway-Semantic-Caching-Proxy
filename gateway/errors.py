"""Error types that map cleanly onto OpenAI-style JSON error bodies."""

from __future__ import annotations

RETRYABLE_UPSTREAM_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class GatewayError(Exception):
    status_code: int = 500
    error_type: str = "server_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        code: str | None = None,
        retry_after: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        self.code = code
        self.retry_after = retry_after
        self.headers = headers or {}

    def to_body(self) -> dict:
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


class InvalidRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"


class ModelNotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"


class DeadlineExceeded(GatewayError):
    """The client's own time budget (x-request-timeout) ran out."""

    status_code = 504
    error_type = "timeout"


class ProviderError(GatewayError):
    """An upstream provider failed. ``upstream_status`` is what the provider returned;
    ``status_code`` is what the gateway returns to its own client."""

    error_type = "upstream_error"

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        upstream_status: int,
        retry_after: float | None = None,
    ) -> None:
        # Our own credentials failing upstream is a gateway problem, not the client's.
        if upstream_status in (401, 403):
            client_status = 502
        elif upstream_status == 529:
            client_status = 503
        else:
            client_status = upstream_status
        super().__init__(
            f"{provider}: {message}",
            status_code=client_status,
            code=f"upstream_{upstream_status}",
            retry_after=retry_after,
        )
        self.provider = provider
        self.upstream_status = upstream_status

    @property
    def retryable(self) -> bool:
        return self.upstream_status in RETRYABLE_UPSTREAM_STATUSES
