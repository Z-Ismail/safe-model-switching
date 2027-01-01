"""The real worker, without the metrics port, so several can run at once."""

import prometheus_client

prometheus_client.start_http_server = lambda *a: None

from switching import worker  # noqa: E402

worker.start_http_server = lambda *a: None
worker.main()
