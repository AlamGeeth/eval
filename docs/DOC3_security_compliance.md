# NovaCloud Security and Compliance Policy

[DOC3-P01] All data in transit between clients and NovaCloud ingestion endpoints must use TLS 1.3 (TLS 1.2 is accepted only for legacy webhooks). Data at rest inside the Event Store is encrypted using AES-256-GCM with keys rotated automatically every 90 days.

[DOC3-P02] API authentication uses scoped Bearer tokens prefixed with `nc_live_` for production and `nc_test_` for sandbox environments. Tokens expire automatically after 180 days unless configured with a shorter TTL by an organization admin.

[DOC3-P03] NovaCloud holds SOC 2 Type II and ISO 27001 certifications. HIPAA Business Associate Agreements (BAAs) are available exclusively on Enterprise plans deployed in `us-east-1` with Customer-Managed Encryption Keys (CMEK) enabled.

[DOC3-P04] Audit logs capturing token creation, role changes, and sink modifications are retained immutably for 180 days on Growth and 730 days on Enterprise. Starter plans do not include audit log exports.
