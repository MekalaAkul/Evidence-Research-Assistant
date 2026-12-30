"""Step 3: our own error taxonomy.

The rest of the app never sees httpx exceptions or raw HTTP statuses. It sees these, and asks one
question: "is it worth trying again?"

    ServiceError               anything an outside service can do to us; carries `retryable`
    |- LLMError                the language model API
    |  |- TransientError          retry might help (network, timeout, 5xx, 429, 202 pending)
    |  |  `- RateLimitedError       429; carries retry_after seconds from the server
    |  |- PermanentError          retrying the SAME request can never work
    |  |   |- AuthError           401/403: bad or unauthorised key (NVIDIA answers a bad key with 403)
    |  |   |- ModelNotFoundError  404: model retired or misspelled
    |  |   `- BadRequestError     400/413/422: our request is wrong or too big
    |  `- ModelOutputError        the API call worked; the CONTENT is unusable
    |      |- TruncatedError      finish_reason == "length" (ran out of tokens)
    |      `- EmptyOutputError    200 OK but no text
    |- SearchError             the web search provider. NOT an LLMError on purpose: the pipeline skips a sub-question
    |  |                       on LLMError, and a search outage must never be skipped that way
    |  |- SearchTransientError    retry might help
    |  |   `- SearchRateLimitedError  carries retry_after
    |  |- SearchAuthError, SearchQuotaError, SearchRequestError   never retried
    `- RankerUnavailableError  the reranker could not be used (bad key, quota, service down, a reply we cannot trust)
        `- RankerTransientError    retry might help
            `- RankerRateLimitedError  carries retry_after

`retryable` is the flag retry.py reads. ModelOutputError is NOT retried by the transport retry loop:
repeating an identical request tends to repeat the failure, so structured.py handles it differently
(repair prompt / bigger budget).
"""


class ServiceError(Exception):
    retryable = False
    attempts = 1  # transport attempts made; retry_call overwrites it

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 request_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code            # the provider's machine-readable code when it gives one, or ours ("timeout", "quota")
        self.request_id = request_id

    def __str__(self) -> str:
        return f"{type(self).__name__}(status={self.status}, code={self.code}): {self.message}"


class LLMError(ServiceError):
    """A failure of the language model API (or of what it returned)."""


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


class SearchError(ServiceError):
    """The search provider failed. Deliberately not an LLMError (see the module docstring)."""


class SearchTransientError(SearchError):
    retryable = True


class SearchRateLimitedError(SearchTransientError):
    def __init__(self, message: str, *, retry_after: float | None = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after


class SearchAuthError(SearchError):
    pass


class SearchQuotaError(SearchError):
    pass


class SearchRequestError(SearchError):
    pass


class RankerUnavailableError(ServiceError):
    """The reranker cannot be used. Never silently replaced by a weaker ranking (blueprint invariant I8)."""


class RankerTransientError(RankerUnavailableError):
    """A reranker failure that may pass (network, timeout, 5xx, 429). Still a RankerUnavailableError once retries run out."""
    retryable = True


class RankerRateLimitedError(RankerTransientError):
    def __init__(self, message: str, *, retry_after: float | None = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after
