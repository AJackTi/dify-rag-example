# NovaPay — PCI-DSS v4.0 Cardholder Data Controls (`PCI-4.0`)

Mandatory security controls governing cardholder data handling across NovaPay APIs and partner integrations.

## Tokenization & Scope Reduction (`PCI-4.0`)
- Under **`PCI-4.0`**, partner backends must never persist raw Primary Account Numbers (PAN); exchange card inputs via NovaPay Vault into opaque tokens prefixed with **`tok_live_`**.
- Publicly reachable checkout endpoints must complete a quarterly Approved Scanning Vendor scan (**`ASV-QTR`**) with zero CVSS >= 4.0 findings.
