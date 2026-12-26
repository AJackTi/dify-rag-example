# NovaPay — Chargeback & Dispute Representment SOP

Standard operating procedure for handling card-network disputes on the NovaPay payment gateway.

## Dispute Code `CBK-4855` (Goods or Services Not Provided)
- Merchants have a strict **7-day representment window** from webhook notification to submit dispute evidence via the Merchant Dispute Portal.
- Required evidence bundle **`EVID-3DS2`** must include the 3-D Secure 2 CAVV cryptogram, signed delivery confirmation, and customer IP/device fingerprint.
- Auto-accept threshold: disputes below **$15 USD** are automatically conceded unless flagged as repeat friendly fraud.
