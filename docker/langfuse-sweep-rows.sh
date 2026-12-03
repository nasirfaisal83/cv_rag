#!/bin/sh
# Runs inside the ClickHouse container of Langfuse (compose.yml, profile trace), beside the server.
#
# When a trace is deleted, Langfuse only MARKS its rows as deleted: they are hidden from every query, but their text
# stays in the files on disk until ClickHouse happens to rewrite them, which for a small table can be never
# (measured, phase 11). Every minute, this asks for each table that has such hidden rows to be rewritten without them
# (APPLY DELETED MASK, the statement Langfuse's own cleaner uses, which is off by default and skips the current
# month). The old files are then removed by ClickHouse itself (old_parts_lifetime, clickhouse-small.xml).
# One statement per table, and only when that table has nothing else being rewritten.
# A pass that fails says so in the container's log, by its exit code only: a clean-up that stopped must not be silent.
query() {
    CLICKHOUSE_PASSWORD="$(cat /run/secrets/langfuse_clickhouse_password)" clickhouse-client --host 127.0.0.1 -u clickhouse -q "$1" 2>/dev/null
}
while sleep "${SWEEP_EVERY:-60}"; do
    tables=$(query "SELECT DISTINCT table FROM system.parts WHERE database = currentDatabase() AND active AND has_lightweight_delete") \
        || { echo "langfuse-sweep-rows: ClickHouse could not be asked (exit $?)" >&2; continue; }
    for table in $tables; do
        case "$table" in *[!a-z0-9_]*) continue ;; esac
        busy=$(query "SELECT count() FROM system.mutations WHERE database = currentDatabase() AND table = '$table' AND NOT is_done")
        if [ "$busy" = "0" ]; then
            query "ALTER TABLE $table APPLY DELETED MASK" >/dev/null \
                || echo "langfuse-sweep-rows: hidden rows were not removed (exit $?)" >&2
        fi
    done
done
