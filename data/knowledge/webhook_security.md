# NovaPay — Webhook Signing & Retry Security Guide

Cryptographic verification requirements for all outbound NovaPay event webhooks.

## Signature Verification (`HMAC-SHA256`)
- Every webhook request includes header **`X-NovaPay-Signature`** containing `t=<unix_ts>,v1=<hex_hmac>` computed with **`HMAC-SHA256`** over `<unix_ts>.<raw_request_body>`.
- Reject any webhook whose timestamp `t` differs from server UTC time by more than **300 seconds** (replay protection window).

## Delivery Retries (`EXP-BACKOFF-5`)
- Non-2xx responses trigger retry policy **`EXP-BACKOFF-5`** (5 exponential backoff attempts over 12 hours) before dead-letter queueing.
