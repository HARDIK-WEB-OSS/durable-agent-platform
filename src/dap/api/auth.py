"""Who is calling: one operator token (sees every run) and per-tester tokens (own runs only).

With no token configured at all the API is open and every caller is the operator: local
development only. APP_ENV=production refuses to start that way (Settings.check_production).
"""

import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from dap.config import Settings


@dataclass(frozen=True)
class Caller:
    owner: str | None  # tester id stored on their runs; None for the operator
    operator: bool


OPERATOR = Caller(owner=None, operator=True)


@dataclass(frozen=True)
class TokenTable:
    operator: bytes | None
    testers: tuple[tuple[str, bytes], ...]

    @classmethod
    def from_settings(cls, settings: Settings) -> "TokenTable":
        op = settings.api_token.get_secret_value().encode() if settings.api_token else None
        testers = tuple(
            (name, tok.get_secret_value().encode()) for name, tok in settings.api_tokens.items()
        )
        return cls(op, testers)

    @property
    def open(self) -> bool:
        return self.operator is None and not self.testers

    def lookup(self, given: str) -> Caller | None:
        raw = given.encode()
        found: Caller | None = None
        # Compare against every token so the time taken does not reveal which one matched.
        if self.operator is not None and hmac.compare_digest(raw, self.operator):
            found = OPERATOR
        for name, tok in self.testers:
            if hmac.compare_digest(raw, tok) and found is None:
                found = Caller(owner=name, operator=False)
        return found


bearer = HTTPBearer(auto_error=False, description="Your tester token")


async def current_caller(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Caller:
    table: TokenTable = request.app.state.tokens
    if table.open:
        return OPERATOR
    caller = table.lookup(creds.credentials) if creds is not None else None
    if caller is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing or wrong API token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return caller


CallerDep = Annotated[Caller, Depends(current_caller)]
