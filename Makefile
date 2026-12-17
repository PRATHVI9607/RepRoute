# One-command shortcuts. Everything runs in the locked uv environment.
.PHONY: pi-up pi-down pi-status pi-logs docker-loop setup setup-gpu verify lint types tests check data folds profile experiments figures report paper-artifacts mini-paper demo demo-replay demo-pack demo-cloud demo-edge demo-all bench-service

setup:            ## CPU-only lab environment (the default, PRD §10)
	uv sync --extra lab --extra cpu --all-groups --frozen
setup-gpu:        ## same, with the CUDA 13.0 build of torch
	uv sync --extra lab --extra gpu --all-groups --frozen
verify:
	uv run --no-sync python scripts/verify_env.py
lint:
	uv run --no-sync nox -s lint
types:
	uv run --no-sync nox -s types
tests:
	uv run --no-sync nox -s tests
check: lint types tests

data:             ## download the Paderborn archives and build data/processed + split manifests
	uv run --no-sync python scripts/download_data.py
	uv run --no-sync python scripts/download_traces.py
	uv run --no-sync python scripts/prepare_pu.py
folds:            ## train models and build the Disagreement Table (FOLDS / REPEATS overridable)
	uv run --no-sync kai folds --folds $(or $(FOLDS),5) --repeats $(or $(REPEATS),1)
profile:
	uv run --no-sync kai exp e1
experiments: profile
	for e in e2 e3 e5 e5pi e6 e8 e10 e4 e7; do uv run --no-sync kai exp $$e || exit 1; done
figures:
	uv run --no-sync python -m kai.analysis.plots
docker-loop:      ## closed loop in containers with kernel shaping, then the DES-vs-Docker comparison (E7d)
	uv run --no-sync kai replay $(FOLD) data/processed/replay.npz --n 300
	mkdir -p experiments/docker
	for r in 256kbit 1mbit 5mbit; do \
	  BUNDLE=$(BUNDLE) RATE=$$r N=300 docker compose -f docker/compose.yaml up --build --abort-on-container-exit || exit 1; \
	done
	uv run --no-sync kai exp e7d
report:
	uv run --no-sync python scripts/report.py
paper-artifacts: experiments figures report   ## regenerate every number, figure and results.md
mini-paper:       ## tiny synthetic end-to-end run used by the nightly CI job
	uv run --no-sync pytest tests/golden -m slow -q -n 0 --no-cov
demo-replay:      ## replay one Sleep-EDF test night through the real edge/cloud runtime (ADR 0033), writes experiments/demo/
	KAI_WORK=transfer/sleepedf nice -n 10 uv run --no-sync python scripts/demo.py
BENCH_ORIGIN ?= http://localhost:5173
BENCH_PORT ?= 8766
bench-service:   ## optional live replay service for /bench (:8766; needs REPROUTE_BENCH_TOKEN, BENCH_WINDOWS, BENCH_BUNDLE, BENCH_OUT)
	@test -n "$$REPROUTE_BENCH_TOKEN" || (echo "Set REPROUTE_BENCH_TOKEN to a local secret" >&2; exit 1)
	@test -n "$(BENCH_WINDOWS)" || (echo "Set BENCH_WINDOWS to a processed WindowSet .npz" >&2; exit 1)
	@test -n "$(BENCH_BUNDLE)" || (echo "Set BENCH_BUNDLE to a compatible bundle directory" >&2; exit 1)
	@test -n "$(BENCH_OUT)" || (echo "Set BENCH_OUT to a new output root directory" >&2; exit 1)
	mkdir -p "$(BENCH_OUT)"
	REPROUTE_BENCH_TOKEN="$$REPROUTE_BENCH_TOKEN" uv run --locked --no-sync --with fastapi --with uvicorn python -m scripts.bench_service --dataset "$(BENCH_WINDOWS)" --bundle "$(BENCH_BUNDLE)" --output-root "$(BENCH_OUT)" --origin "$(BENCH_ORIGIN)" --port "$(BENCH_PORT)"

demo-pack:        ## stage the HAR bundle + 500 test windows in dist-pi/demo (TLS=1 adds an edge certificate for a second laptop)
	TLS=$(TLS) scripts/demo_link.sh pack
demo-cloud:       ## demo cloud: prints one line per window; the Live edge page shows the same stream
	scripts/demo_link.sh cloud
demo-all:         ## everything in one go: one terminal window each for dashboard, cloud, bench service, edge (N=, PERIOD_MS=, BENCH=0)
	N=$(N) PERIOD_MS=$(PERIOD_MS) scripts/demo_all.sh
demo-edge:        ## demo edge: CLOUD=<cloud laptop ip> (default 127.0.0.1), PERIOD_MS=1000
	CLOUD=$(CLOUD) PERIOD_MS=$(PERIOD_MS) scripts/demo_link.sh edge
TLS ?= 0
CLOUD ?= 127.0.0.1
PERIOD_MS ?= 1000
REPROUTE_LIVE_TELEMETRY ?= $(CURDIR)/transfer/har/experiments/live/cloud-telemetry.jsonl
export REPROUTE_LIVE_TELEMETRY
REPROUTE_REPLAY_TOKEN ?= $(REPLAY_TOKEN)
export REPROUTE_REPLAY_TOKEN
demo:             ## dashboard: API :8000 + UI :5173; the SHHS replay service :8765 only if REPLAY_TOKEN is set (needs REPLAY_IN, REPLAY_OUT)
	@trap 'kill 0' EXIT INT TERM; \
	(REPROUTE_REPO_ROOT=$(CURDIR) uv run --locked --no-sync --with fastapi --with uvicorn uvicorn --app-dir backend app.main:app --port 8000) & \
	$(if $(REPROUTE_REPLAY_TOKEN),(uv run --locked --no-sync --with fastapi --with uvicorn python -m scripts.replay_service --input-root "$(REPLAY_IN)" --output-root "$(REPLAY_OUT)") &) \
	(cd frontend && npm run dev -- --port 5173) & \
	wait

PI ?= hikigaya@fuyutsuki.local
DS ?= har
pi-up:            ## install + start the cloud user service for DS (TLS_DIR=… or PLAIN=1; BUNDLE_ID, PORT optional), then start kai-edge on the Pi
	DS=$(DS) deploy/install-cloud-service.sh
	systemctl --user start kai-cloud
	ssh $(PI) 'sudo systemctl start kai-edge'
pi-down:          ## stop kai-edge on the Pi, then the cloud user service
	ssh $(PI) 'sudo systemctl stop kai-edge'
	systemctl --user stop kai-cloud
pi-status:        ## cloud service state, Pi service state, last 5 Pi journal lines, Pi temperature and throttle flags
	@echo "cloud: $$(systemctl --user is-active kai-cloud)"
	@ssh $(PI) 'echo "edge: $$(systemctl is-active kai-edge)"; journalctl -u kai-edge -n 5 --no-pager; vcgencmd measure_temp get_throttled'
pi-logs:          ## follow both journals (Ctrl-C stops)
	@journalctl --user -u kai-cloud -f -n 10 & p=$$!; trap 'kill $$p' EXIT; ssh $(PI) 'journalctl -u kai-edge -f -n 10'
