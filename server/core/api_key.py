"""QE_API_KEY: an optional key for the API port. Unset or empty: no check, no middleware."""
import secrets

from fastapi.responses import JSONResponse

OPEN_PATHS = ("/health",)  # monitors and load balancers ask without a key


def log_value(name, value):
    """The value of an environment variable as the start-up log may show it: the log is a plain file, no place for a key."""
    return "***" if value and name.endswith("_API_KEY") else value


def given_key(headers):
    """The key of a request: `Authorization: Bearer <key>` (OpenAI clients) or `x-api-key: <key>` (Anthropic clients)."""
    scheme, _, key = headers.get("authorization", "").partition(" ")
    return key.strip() if scheme.lower() == "bearer" else headers.get("x-api-key", "")


def require_api_key(app, key):
    """Every path of `app` but OPEN_PATHS answers 401 without the key."""
    if not key:
        return
    want = key.encode()

    @app.middleware("http")
    async def check(request, call_next):
        # (bytes: compare_digest refuses text that is not ASCII)
        if request.url.path not in OPEN_PATHS and not secrets.compare_digest(given_key(request.headers).encode(), want):
            return JSONResponse(status_code=401, headers={"WWW-Authenticate": "Bearer"}, content={
                "error": {"type": "authentication_error", "message": "missing or wrong API key"}})
        return await call_next(request)
