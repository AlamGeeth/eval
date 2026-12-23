# NovaCloud Platform Overview

[DOC1-P01] NovaCloud is a managed serverless event-streaming platform founded in 2022 and headquartered in Bengaluru, India. Its primary compute engine is called **PulseEngine**, which executes stateless event handlers in isolated micro-containers with cold starts under 45 milliseconds.

[DOC1-P02] Every NovaCloud workspace belongs to one of three hosting regions: `ap-south-1` (Mumbai), `eu-central-1` (Frankfurt), or `us-east-1` (Virginia). Workspaces cannot span multiple primary regions on the Starter or Growth plans; multi-region active-active replication is available only on the Enterprise plan.

[DOC1-P03] Supported native SDKs in NovaCloud v3.4 include Python 3.10+, TypeScript/Node.js 20+, and Go 1.22+. Java and Rust SDKs are currently in private beta and are not covered by production SLAs.

[DOC1-P04] The default event retention window in the NovaCloud Event Store is 14 days on Starter, 45 days on Growth, and 365 days on Enterprise. Customers can export expired events automatically to Amazon S3 or Google Cloud Storage using the Archive Sink connector.

[DOC1-P05] NovaCloud was founded by **Ananya Rao**, who serves as the company's current Chief Executive Officer (CEO).
