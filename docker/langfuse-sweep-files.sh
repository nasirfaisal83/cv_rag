#!/bin/sh
# Runs inside the MinIO container of Langfuse (compose.yml, profile trace), beside the server.
#
# Langfuse keeps every upload it receives as a file (events/otel/...), reads it into ClickHouse within seconds, and
# then never deletes it: not when the trace is deleted either (measured, phase 11). A trace can hold CV text, so the
# raw copy must not outlive it. Every minute, this removes the uploads that are older than RAW_KEEP (ten minutes):
# long enough for Langfuse's worker to have read them, short enough that a raw copy is gone long before its trace is.
# The password is read from the mounted file and handed to mc in its environment: no command line carries it.
# A pass that fails says so in the container's log, by its exit code only: a clean-up that stopped must not be silent.
#
#   sh /sweep-files.sh once     one pass and stop (the integration test runs it with RAW_KEEP=1s, not to wait ten minutes)
sweep() {
    MC_HOST_local="http://minio:$(cat /run/secrets/langfuse_minio_password)@127.0.0.1:9000" \
        mc rm --recursive --force --older-than "${RAW_KEEP:-10m}" local/langfuse/events/otel/ >/dev/null 2>&1 \
        || echo "langfuse-sweep-files: raw uploads were not removed (mc exit $?)" >&2
}
if [ "$1" = "once" ]; then
    sweep
    exit 0
fi
while sleep "${SWEEP_EVERY:-60}"; do
    sweep
done
