# Go prototypes

Three small standalone services written to try out Go next to the Python API.
None of them is deployed, and the live demo does not use them.

| Service     | Port | What it does |
| :---------- | :--- | :----------- |
| `gateway`   | 8080 | Reverse proxy to the API on `localhost:8000`, limiting each IP to a burst of 5 requests, then 1 per second. |
| `scraper`   | 8082 | `POST /api/v1/scrape` with `{"urls": [...]}` downloads the URLs concurrently and returns each status and size. It keeps no content. |
| `websocket` | 8081 | Sends every message published to the Redis channel `aether_events` to the clients connected at `/ws`. It needs a Redis on `localhost:6379`, and nothing in this repository publishes to that channel. |

Run one from its folder with `go run .`, and the gateway test with `go test ./...`.

They have no authentication. The scraper fetches any URL it receives and the
WebSocket service accepts any origin, so do not expose them to the internet.
