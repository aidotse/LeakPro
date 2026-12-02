import React, { useEffect, useRef, useState } from "react";
import { api, errorDetail, logsSocketUrl } from "../../api";
import { ModelEntry } from "./Step4Models";

interface Props {
  jobId: string;
  models: ModelEntry[];
  onDone: () => void;
  onRestart: () => void;
}

// "queued": submitted, waiting for an audit worker (cancellable); "running": the worker started it.
type RunStatus = "idle" | "queued" | "running" | "done" | "failed";

export default function Step6Run({ jobId, models, onDone, onRestart }: Props) {
  const [status, setStatus] = useState<RunStatus>("idle");
  const [position, setPosition] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [elapsed, setElapsed] = useState(0);
  const logEndRef = useRef<HTMLDivElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  // While queued, keep the queue position current; the log stream reports the switch to running.
  useEffect(() => {
    if (status !== "queued") return;
    const poll = setInterval(() => {
      api.getStatus(jobId).then((s) => setPosition(s.queue_position ?? null)).catch(() => { /* next poll */ });
    }, 2000);
    return () => clearInterval(poll);
  }, [status, jobId]);

  const stopTimer = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
  };

  const launch = async () => {
    setError(null);
    setLogs([]);
    setElapsed(0);

    let res;
    try {
      res = await api.startAudit(jobId);
    } catch (e) {
      // 409 (already queued or running) or 429 (too many audits waiting)
      setError(errorDetail(e));
      return;
    }
    setStatus(res.status === "queued" ? "queued" : "running");
    setPosition(res.queue_position ?? null);
    timerRef.current = setInterval(() => setElapsed((e) => e + 1), 1000);

    // Stream from this audit's first line, so lines of earlier runs (training) are not replayed.
    const ws = new WebSocket(logsSocketUrl(jobId, res.log_seq));
    wsRef.current = ws;

    ws.onmessage = (e) => {
      const msg: string = e.data;
      if (msg.startsWith("__STATUS__")) {
        const s = msg.replace("__STATUS__", "");
        if (s === "queued") return;
        if (s === "running") {
          setStatus("running");
          setPosition(null);
          setElapsed(0);
          return;
        }
        if (s === "pending") {
          // The queued audit was cancelled (here or in another tab).
          stopTimer();
          ws.close();
          setStatus("idle");
          return;
        }
        setStatus(s === "done" ? "done" : "failed");
        stopTimer();
        ws.close();
        if (s === "done") setTimeout(onDone, 1500);
        // The reason, also when the log shows no traceback (e.g. the log buffer dropped it).
        else api.getStatus(jobId).then((st) => { if (st.error) setError(st.error); }).catch(() => { /* log only */ });
      } else if (!msg.startsWith("__")) {
        // Other control lines (training progress, metrics) are not audit output.
        setLogs((prev) => [...prev, msg]);
      }
    };

    ws.onerror = () => {
      setStatus("failed");
      stopTimer();
    };
  };

  const cancel = async () => {
    try {
      await api.cancelAudit(jobId);
      wsRef.current?.close();
      stopTimer();
      setStatus("idle");
      setPosition(null);
    } catch (e) {
      // 409: it started in the meantime; running audits cannot be cancelled.
      setError(errorDetail(e));
    }
  };

  const fmtElapsed = (s: number) =>
    `${Math.floor(s / 60).toString().padStart(2, "0")}:${(s % 60).toString().padStart(2, "0")}`;

  return (
    <div className="flex flex-col gap-8">
      <div className="space-y-2">
        <h2 className="text-4xl font-black tracking-tight">Run Audit</h2>
        <p className="text-slate-600 dark:text-slate-200 text-lg max-w-2xl">
          {models.length} model{models.length !== 1 ? "s" : ""} queued. The audit runs in the
          background. You can watch the live log below.
        </p>
      </div>

      {/* Summary cards */}
      <div className="flex gap-4 flex-wrap">
        {models.map((m) => (
          <div key={m.name} className="flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-200 dark:border-surface-border bg-slate-50/50 dark:bg-surface/50 text-sm">
            <span className="material-symbols-outlined text-primary text-base">psychology</span>
            <span className="font-semibold">{m.name}</span>
            {m.dpsgd && <span className="text-xs text-blue-500 font-semibold">DP-SGD</span>}
          </div>
        ))}
      </div>

      {/* Launch button */}
      {status === "idle" && (
        <button
          onClick={launch}
          className="self-start px-8 py-3 rounded-lg bg-slate-700 text-cream border border-primary font-bold text-lg hover:bg-slate-600 transition-colors flex items-center gap-3 shadow-xl shadow-black/30"
        >
          <span className="material-symbols-outlined">rocket_launch</span>
          Launch Audit
        </button>
      )}

      {error && (
        <div className="flex items-start gap-2 text-sm text-red-500">
          <span className="material-symbols-outlined text-base">error</span>
          <span className="break-words min-w-0">{error}</span>
        </div>
      )}

      {/* Queued: waiting for an audit worker; can still be cancelled */}
      {status === "queued" && (
        <div className="flex items-center gap-3 text-slate-600 dark:text-slate-200">
          <span className="material-symbols-outlined text-primary">hourglass_top</span>
          <span className="font-semibold">Queued{position ? ` (position ${position})` : ""}…</span>
          <span className="text-sm">Waiting for an audit worker.</span>
          <button
            onClick={cancel}
            className="flex items-center gap-1 px-3 py-1 rounded-lg border border-slate-300 dark:border-surface-border text-sm font-bold hover:bg-slate-50 dark:hover:bg-surface-2 transition-colors"
          >
            <span className="material-symbols-outlined text-base">close</span>
            Cancel
          </button>
        </div>
      )}

      {/* Running state */}
      {status === "running" && (
        <div className="flex items-center gap-3 text-slate-600 dark:text-slate-200">
          <span className="material-symbols-outlined text-primary animate-spin">sync</span>
          <span className="font-semibold">Running…</span>
          <span className="font-mono text-sm">{fmtElapsed(elapsed)}</span>
        </div>
      )}

      {/* Done */}
      {status === "done" && (
        <div className="flex items-center gap-3 text-green-600 dark:text-green-400 font-bold">
          <span className="material-symbols-outlined">check_circle</span>
          Audit complete. Loading results...
        </div>
      )}

      {/* Failed */}
      {status === "failed" && (
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-3 text-red-500 font-bold">
            <span className="material-symbols-outlined">error</span>
            Audit failed. Check logs below.
          </div>
          <button
            onClick={onRestart}
            className="self-start flex items-center gap-2 px-5 py-2 rounded-lg border border-slate-300 dark:border-surface-border text-sm font-bold hover:bg-slate-50 dark:hover:bg-surface-2 transition-colors"
          >
            <span className="material-symbols-outlined text-base">restart_alt</span>
            Start Over
          </button>
        </div>
      )}

      {/* Log path info */}
      {status !== "idle" && (
        <p className="text-xs text-slate-500 dark:text-slate-200 flex items-center gap-1">
          <span className="material-symbols-outlined text-sm">save</span>
          Log saved to <code className="font-mono">leakpro_output/{"<model_name>"}/leakpro.log</code> inside your job folder.
        </p>
      )}

      {/* Live log terminal — always visible once launched */}
      {status !== "idle" && (
        <div className="rounded-xl border border-slate-200 dark:border-surface-border overflow-hidden">
          <div className="px-4 py-2 bg-slate-100 dark:bg-surface border-b border-slate-200 dark:border-surface-border text-xs font-mono text-slate-500 flex items-center gap-2">
            <span className={`size-2.5 rounded-full ${status === "running" ? "bg-green-400 animate-pulse" : status === "queued" ? "bg-amber-400 animate-pulse" : status === "done" ? "bg-green-400" : "bg-red-400"}`} />
            Live output
            {status === "running" && <span className="ml-auto font-mono">{fmtElapsed(elapsed)}</span>}
          </div>
          <div className="bg-slate-950 p-4 h-72 overflow-y-auto font-mono text-xs text-slate-300 space-y-0.5">
            {logs.length === 0 && (
              <span className="text-slate-600 animate-pulse">Waiting for output…</span>
            )}
            {logs.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
            <div ref={logEndRef} />
          </div>
        </div>
      )}
    </div>
  );
}
