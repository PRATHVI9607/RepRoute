# Fault test (2026-12-10)

Pi `<user>@<pi>`, dataset har, resume budget 90 s. Resume = new lines in the cloud telemetry. Exploratory.

| scenario | result | time to resume | detail |
|---|---|---|---|
| a cloud killed | PASS | 22.1 s | edge (EdgeLinkError lines, starts) after 10 s outage: 1 0; budget 90 s |
| b wifi down | PASS | 34.6 s | off 20 s; Pi reachable after 33.4 s; edge (EdgeLinkError lines, starts): 0 0; budget 90 s after return |
| c pi reboot | PASS | 51.0 s | Pi reachable after 35.0 s; stream resumed from boot (budget 90 s after ssh is up) |
| d cloud late | PASS | 19.1 s | cloud started 10 s after the edge; edge (EdgeLinkError lines, starts): 0 0; budget 90 s |
