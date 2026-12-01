"""Step 3: our own error taxonomy.

The rest of the app never sees groq/httpx exceptions. It sees these, and asks one
question: "is it worth trying again?"

    LLMError
    |- TransientError          retry might help (network, timeout, 5xx, 429)
    |   `- RateLimitedError    429; carries retry_after seconds from the server
    |- PermanentError          retrying the SAME request can never work
    |   |- AuthError           401/403: bad or unauthorised key
    |   |- ModelNotFoundError  404: model retired or misspelled
    |   `- BadRequestError     400/413/422: our request is wrong or too big
    `- ModelOutputError        the API call worked; the CONTENT is unusable
        |- TruncatedError      finish_reason == "length" (ran out of tokens)
        `- EmptyOutputError    200 OK but no text

`retryable` is the flag retry.py (step 4) will read. ModelOutputError is NOT retried by
the transport retry loop: repeating an identical request tends to repeat the failure, so
step 6 handles it differently (repair prompt / bigger budget).
"""


class LLMError(Exception):
    retryable = False
    attempts = 1  # transport attempts made; retry_call overwrites it

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 request_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code            # Groq's machine-readable error code, e.g. "model_not_found"
        self.request_id = request_id

    def __str__(self) -> str:
        return f"{type(self).__name__}(status={self.status}, code={self.code}): {self.message}"


class TransientError(LLMError):
    retryable = True


class RateLimitedError(TransientError):
    def __init__(self, message: str, *, retry_after: float | None = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after  # seconds the server told us to wait (may be None)


class PermanentError(LLMError):
    retryable = False


class AuthError(PermanentError):
    pass


class ModelNotFoundError(PermanentError):
    pass


class BadRequestError(PermanentError):
    pass


class ModelOutputError(LLMError):
    retryable = False

    def __init__(self, message: str, *, result=None, **kw):
        super().__init__(message, **kw)
        self.result = result  # the LLMResult we did get, for logging/repair


class TruncatedError(ModelOutputError):
    pass


class EmptyOutputError(ModelOutputError):
    pass
