# NovaPay — Merchant Settlement & Payout Schedule

Clearing cutoffs, FX conversion spreads, and reserve hold rules for NovaPay merchant accounts.

## Daily Clearing (`SETTLE-T1`)
- Standard card settlements clear on **`SETTLE-T1`** (next business day) for captures submitted before the **17:00 UTC** daily cutoff.
- Multi-currency payouts incur a transparent **0.35% FX spread** over the ECB mid-market reference rate.

## Risk & ACH Reserve Holds
- Code **`HOLD-902`** places a temporary **10% rolling reserve for 14 days** when weekly refund volume exceeds 4% of gross processing volume.
