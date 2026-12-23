# NovaCloud API Limits and Pricing Tiers

[DOC2-P01] The **Starter** plan costs $0 per month and includes up to 250,000 events per month, a rate limit of 60 requests per second (RPS), and 3 team seats. Workspaces on Starter automatically pause ingestion when monthly quota reaches 100%.

[DOC2-P02] The **Growth** plan costs $199 per month and includes 5,000,000 events per month, a rate limit of 500 RPS, and 15 team seats. Overage events on Growth are billed at $18 per additional 1,000,000 events.

[DOC2-P03] The **Enterprise** plan uses custom annual pricing starting at $2,400 per month with dedicated throughput pools beginning at 5,000 RPS, unlimited team seats, and custom retention policies.

[DOC2-P04] Maximum single event payload size is 256 KB on Starter and Growth plans, and 1 MB on Enterprise. Payloads exceeding the limit receive HTTP status code `413 Payload Too Large` and are not queued.

[DOC2-P05] When a client exceeds its requests-per-second quota, the API returns HTTP `429 Too Many Requests` along with a `Retry-After` header indicating seconds to wait before retrying.
