"""Bybit V5 authenticated live order & position execution client (Hedge Mode)."""

from __future__ import annotations

import hashlib
import hmac
import json
import asyncio
import logging
import uuid
from decimal import Decimal
from typing import Any, Callable
from urllib.parse import urlencode

import httpx

from src.core.strategy import round_price_with_cfg, round_qty_with_cfg
from src.models import AppConfig, OrderAction, OrderIntent, Side, utc_now_ms

logger = logging.getLogger(__name__)

BYBIT_MAINNET_URL = "https://api.bybit.com"
BYBIT_TESTNET_URL = "https://api-testnet.bybit.com"

# Bybit V5 idempotent codes: mode already set / leverage unchanged
_IDEMPOTENT_RETCODES = {110025, 110043}
# Duplicate orderLinkId: the order from an earlier (timed-out) attempt already exists
_DUPLICATE_ORDER_LINK_RETCODES = {110072}
# Transient server-side codes worth retrying (system busy / rate limit)
_RETRYABLE_RETCODES = {10006, 10016}


class BybitBrokerError(RuntimeError):
    """Raised when a signed Bybit V5 private endpoint fails."""


class _RetryableBybitError(RuntimeError):
    """Internal: transient failure that may be retried."""


def _format_num(value: float) -> str:
    dec = Decimal(str(value)).normalize()
    text = format(dec, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


class BybitLiveBroker:
    """Async Bybit V5 private REST broker with HMAC-SHA256 signing and Hedge Mode support."""

    def __init__(
        self,
        config: AppConfig,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
        base_url: str | None = None,
        recv_window: int = 5000,
        timeout: float = 10.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        time_provider: Callable[[], int] | None = None,
    ) -> None:
        if not api_key or not api_secret:
            raise ValueError("api_key and api_secret must be non-empty")
        self.config = config
        self._api_key = api_key
        self._api_secret = api_secret
        self.testnet = testnet
        self.base_url = (
            base_url.rstrip("/")
            if base_url
            else (BYBIT_TESTNET_URL if testnet else BYBIT_MAINNET_URL)
        )
        self.recv_window = int(recv_window)
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._time_provider = time_provider or utc_now_ms

        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            client_kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "timeout": self.timeout,
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            self._client = httpx.AsyncClient(**client_kwargs)

    async def __aenter__(self) -> "BybitLiveBroker":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def sign_payload(self, timestamp_ms: int, payload_str: str) -> str:
        """Compute Bybit V5 HMAC-SHA256 signature for ``ts + apiKey + recvWindow + payload``."""
        message = f"{timestamp_ms}{self._api_key}{self.recv_window}{payload_str}"
        return hmac.new(
            self._api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _build_signed_headers(self, timestamp_ms: int, payload_str: str) -> dict[str, str]:
        signature = self.sign_payload(timestamp_ms, payload_str)
        return {
            "X-BAPI-API-KEY": self._api_key,
            "X-BAPI-SIGN": signature,
            "X-BAPI-TIMESTAMP": str(timestamp_ms),
            "X-BAPI-RECV-WINDOW": str(self.recv_window),
            "Content-Type": "application/json",
        }

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        allow_idempotent: bool = False,
        retry_safe: bool | None = None,
    ) -> dict[str, Any]:
        """Signed request with bounded retries on transient failures.

        GETs are always retried. POSTs are retried only when ``retry_safe`` is
        True (e.g. an order carrying an ``orderLinkId``, which Bybit de-duplicates),
        so a timed-out order can never be placed twice.
        """
        method_upper = method.upper()
        if method_upper not in ("GET", "POST"):
            raise ValueError(f"Unsupported HTTP method: {method}")
        can_retry = (method_upper == "GET") if retry_safe is None else bool(retry_safe)
        attempts = 1 + (self.max_retries if can_retry else 0)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            if attempt > 0:
                await asyncio.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))
            try:
                return await self._request_once(
                    method_upper, endpoint, params, body, allow_idempotent, is_retry=attempt > 0
                )
            except httpx.TransportError as exc:
                last_exc = BybitBrokerError(f"Network error on {endpoint}: {exc}")
            except _RetryableBybitError as exc:
                last_exc = BybitBrokerError(str(exc))
            logger.warning(
                "Bybit %s %s attempt %d/%d failed: %s",
                method_upper,
                endpoint,
                attempt + 1,
                attempts,
                last_exc,
            )
        assert last_exc is not None
        raise last_exc

    async def _request_once(
        self,
        method_upper: str,
        endpoint: str,
        params: dict[str, Any] | None,
        body: dict[str, Any] | None,
        allow_idempotent: bool,
        is_retry: bool = False,
    ) -> dict[str, Any]:
        ts = int(self._time_provider())

        if method_upper == "GET":
            clean_params = {k: v for k, v in (params or {}).items() if v is not None}
            query_str = urlencode(clean_params)
            headers = self._build_signed_headers(ts, query_str)
            url = f"{endpoint}?{query_str}" if query_str else endpoint
            response = await self._client.get(url, headers=headers)
        else:
            body_str = json.dumps(body or {}, separators=(",", ":"))
            headers = self._build_signed_headers(ts, body_str)
            response = await self._client.post(endpoint, headers=headers, content=body_str)

        if response.status_code >= 500 or response.status_code == 429:
            raise _RetryableBybitError(
                f"Bybit HTTP {response.status_code} on {endpoint}: {response.text[:200]}"
            )
        if response.status_code >= 400:
            raise BybitBrokerError(
                f"Bybit HTTP {response.status_code} on {endpoint}: {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise BybitBrokerError(f"Invalid JSON response from Bybit {endpoint}: {exc}") from exc

        ret_code = payload.get("retCode", 0)
        if ret_code != 0:
            if allow_idempotent and ret_code in _IDEMPOTENT_RETCODES:
                logger.info("Bybit idempotent response on %s: retCode=%s", endpoint, ret_code)
                return payload
            if is_retry and ret_code in _DUPLICATE_ORDER_LINK_RETCODES:
                logger.info(
                    "Order already accepted on an earlier attempt (%s retCode=%s)", endpoint, ret_code
                )
                return payload
            ret_msg = payload.get("retMsg", "Unknown error")
            if ret_code in _RETRYABLE_RETCODES:
                raise _RetryableBybitError(
                    f"Bybit private API error on {endpoint}: retCode={ret_code}, retMsg={ret_msg}"
                )
            raise BybitBrokerError(
                f"Bybit private API error on {endpoint}: retCode={ret_code}, retMsg={ret_msg}"
            )

        return payload

    async def set_hedge_mode(
        self,
        coin: str = "USDT",
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Enable Hedge Mode (Both Sides, mode=3) via ``/v5/position/switch-mode``."""
        body: dict[str, Any] = {
            "category": "linear",
            "mode": 3,
        }
        if symbol is not None:
            body["symbol"] = symbol
        else:
            body["coin"] = coin
        return await self._request(
            "POST",
            "/v5/position/switch-mode",
            body=body,
            allow_idempotent=True,
        )

    async def set_leverage(self, symbol: str, leverage: int | None = None) -> dict[str, Any]:
        """Set isolated/cross buy & sell leverage for ``symbol`` via ``/v5/position/set-leverage``."""
        lev = int(leverage if leverage is not None else self.config.exchange.leverage)
        body = {
            "category": "linear",
            "symbol": symbol,
            "buyLeverage": str(lev),
            "sellLeverage": str(lev),
        }
        return await self._request(
            "POST",
            "/v5/position/set-leverage",
            body=body,
            allow_idempotent=True,
        )

    async def place_order(
        self,
        intent: OrderIntent,
        reduce_only: bool | None = None,
        order_link_id: str | None = None,
    ) -> dict[str, Any]:
        """Place a Hedge-Mode order (``positionIdx=1`` Long, ``positionIdx=2`` Short)."""
        if intent.symbol not in self.config.symbols:
            raise KeyError(f"Unknown symbol '{intent.symbol}' in AppConfig.symbols")

        sym_cfg = self.config.symbols[intent.symbol]
        rounded_qty = round_qty_with_cfg(sym_cfg, intent.qty)
        if rounded_qty <= 0.0:
            raise ValueError(
                f"Order quantity {intent.qty} rounds below min_qty for {intent.symbol}"
            )

        is_close = (
            reduce_only
            if reduce_only is not None
            else (intent.action != OrderAction.OPEN_LAYER)
        )

        # Hedge Mode positionIdx: 1 = Long side, 2 = Short side
        if intent.side == Side.LONG:
            position_idx = 1
            bybit_side = "Sell" if is_close else "Buy"
        else:
            position_idx = 2
            bybit_side = "Buy" if is_close else "Sell"

        is_limit = intent.is_maker and intent.limit_price is not None and intent.limit_price > 0.0
        body: dict[str, Any] = {
            "category": "linear",
            "symbol": intent.symbol,
            "side": bybit_side,
            "orderType": "Limit" if is_limit else "Market",
            "qty": _format_num(rounded_qty),
            "positionIdx": position_idx,
            "reduceOnly": is_close,
        }
        if is_limit and intent.limit_price is not None:
            rounded_px = round_price_with_cfg(sym_cfg, intent.limit_price)
            body["price"] = _format_num(rounded_px)
            body["timeInForce"] = "GTC"
        # Always send an orderLinkId: Bybit rejects a duplicate id, which makes
        # retrying a timed-out create safe (no double fills).
        if order_link_id is None:
            order_link_id = f"mm-{uuid.uuid4().hex[:24]}"
        body["orderLinkId"] = order_link_id

        logger.info(
            "Placing Bybit order: symbol=%s side=%s positionIdx=%d type=%s qty=%s reduceOnly=%s",
            intent.symbol,
            bybit_side,
            position_idx,
            body["orderType"],
            body["qty"],
            is_close,
        )
        return await self._request("POST", "/v5/order/create", body=body, retry_safe=True)

    async def cancel_order(
        self,
        symbol: str,
        order_id: str | None = None,
        order_link_id: str | None = None,
    ) -> dict[str, Any]:
        """Cancel an active order via ``/v5/order/cancel``."""
        if not order_id and not order_link_id:
            raise ValueError("Either order_id or order_link_id must be provided")
        body: dict[str, Any] = {
            "category": "linear",
            "symbol": symbol,
        }
        if order_id is not None:
            body["orderId"] = order_id
        if order_link_id is not None:
            body["orderLinkId"] = order_link_id
        return await self._request("POST", "/v5/order/cancel", body=body, retry_safe=True)

    async def get_positions(
        self,
        symbol: str | None = None,
        settle_coin: str = "USDT",
    ) -> list[dict[str, Any]]:
        """Query open linear positions via ``/v5/position/list``."""
        params: dict[str, Any] = {"category": "linear"}
        if symbol is not None:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = settle_coin
        payload = await self._request("GET", "/v5/position/list", params=params)
        return list(payload.get("result", {}).get("list") or [])

    async def get_wallet_balance(
        self,
        account_type: str = "UNIFIED",
        coin: str | None = "USDT",
    ) -> dict[str, Any]:
        """Query wallet balance via ``/v5/account/wallet-balance``."""
        params: dict[str, Any] = {"accountType": account_type}
        if coin is not None:
            params["coin"] = coin
        payload = await self._request("GET", "/v5/account/wallet-balance", params=params)
        return dict(payload.get("result") or {})

    async def get_open_orders(
        self,
        symbol: str | None = None,
        settle_coin: str = "USDT",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query active/resting linear orders via ``/v5/order/realtime``."""
        params: dict[str, Any] = {"category": "linear", "limit": str(limit)}
        if symbol is not None:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = settle_coin
        payload = await self._request("GET", "/v5/order/realtime", params=params)
        return list(payload.get("result", {}).get("list") or [])

    async def get_closed_pnl(
        self,
        symbol: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query recently closed linear PnL records via ``/v5/position/closed-pnl``."""
        params: dict[str, Any] = {"category": "linear", "limit": str(limit)}
        if symbol is not None:
            params["symbol"] = symbol
        payload = await self._request("GET", "/v5/position/closed-pnl", params=params)
        return list(payload.get("result", {}).get("list") or [])

    async def create_internal_transfer(
        self,
        amount: float,
        coin: str = "USDT",
        from_account_type: str = "UNIFIED",
        to_account_type: str = "FUND",
        transfer_id: str | None = None,
    ) -> dict[str, Any]:
        """Transfer funds between account types under the SAME UID (e.g. UNIFIED -> FUND).

        Uses ``POST /v5/asset/transfer/inter-transfer``. Requires the API key to have
        Bybit's ``Account Transfer`` permission. Does not auto-retry to avoid duplicate
        transfers on ambiguous timeouts.
        """
        amt = round(float(amount), 4)
        if amt <= 0.0:
            raise ValueError(f"Transfer amount must be positive, got {amount}")
        tid = transfer_id or str(uuid.uuid4())
        body = {
            "transferId": tid,
            "coin": str(coin).upper(),
            "amount": _format_num(amt),
            "fromAccountType": str(from_account_type).upper(),
            "toAccountType": str(to_account_type).upper(),
        }
        logger.info(
            "Bybit internal transfer: %s %s %s -> %s (transferId=%s)",
            body["amount"],
            body["coin"],
            body["fromAccountType"],
            body["toAccountType"],
            tid,
        )
        return await self._request(
            "POST", "/v5/asset/transfer/inter-transfer", body=body, retry_safe=False
        )

    async def create_universal_transfer(
        self,
        amount: float,
        from_member_id: int,
        to_member_id: int,
        coin: str = "USDT",
        from_account_type: str = "UNIFIED",
        to_account_type: str = "FUND",
        transfer_id: str | None = None,
    ) -> dict[str, Any]:
        """Transfer funds between Main and Sub accounts (e.g. Sub UNIFIED -> Main FUND).

        Uses ``POST /v5/asset/transfer/universal-transfer``. Bybit requires this call
        to be signed with the **Master (Main) UID** API key that has ``Subaccount Transfer``
        / ``Account Transfer`` permission.
        """
        amt = round(float(amount), 4)
        if amt <= 0.0:
            raise ValueError(f"Transfer amount must be positive, got {amount}")
        if int(from_member_id) == int(to_member_id):
            raise ValueError("from_member_id and to_member_id must differ for universal transfer")
        tid = transfer_id or str(uuid.uuid4())
        body = {
            "transferId": tid,
            "coin": str(coin).upper(),
            "amount": _format_num(amt),
            "fromMemberId": int(from_member_id),
            "toMemberId": int(to_member_id),
            "fromAccountType": str(from_account_type).upper(),
            "toAccountType": str(to_account_type).upper(),
        }
        logger.info(
            "Bybit universal transfer: %s %s UID %d(%s) -> UID %d(%s) (transferId=%s)",
            body["amount"],
            body["coin"],
            body["fromMemberId"],
            body["fromAccountType"],
            body["toMemberId"],
            body["toAccountType"],
            tid,
        )
        return await self._request(
            "POST", "/v5/asset/transfer/universal-transfer", body=body, retry_safe=False
        )


