import type { CropMetrics } from "@/types";
import { CheckCircle2, AlertTriangle } from "lucide-react";

interface MetricsViewProps {
  metrics: CropMetrics[];
  loading: boolean;
  error: string | null;
}

export function MetricsView({ metrics, loading, error }: MetricsViewProps) {
  if (loading) {
    return (
      <div className="rounded-2xl border border-[#262620] bg-[#141411] p-10 text-center text-sm text-[#E1E0CC]/60">
        Loading held-out test metrics...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-2xl border border-[#D96B52]/40 bg-[#D96B52]/10 p-6 text-sm text-[#F3B7A8]">
        {error}
      </div>
    );
  }

  if (metrics.length === 0) {
    return (
      <div className="rounded-2xl border border-[#262620] bg-[#141411] p-10 text-center text-sm text-[#E1E0CC]/60">
        No evaluation reports found yet. Run <code className="text-[#E1E0CC]">python -m ml.evaluate</code> first.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Note */}
      <div className="rounded-xl border border-[#D9A441]/35 bg-[#D9A441]/10 px-4 py-3 text-xs leading-relaxed text-[#EED091]">
        The 85% per-class recall metric is a target, not a guarantee. All scores below are computed on
        deduplicated, near-duplicate-grouped public datasets; local coastal field accuracy should be validated
        with expert-confirmed photographs.
      </div>

      {/* Summary table */}
      <div className="overflow-hidden rounded-2xl border border-[#262620] bg-[#141411]">
        <div className="border-b border-[#262620] px-5 py-3.5">
          <h2 className="text-sm font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
            Held-Out Test Summary
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums sm:text-sm">
            <thead>
              <tr className="border-b border-[#262620] bg-[#10100E] text-[11px] uppercase tracking-[0.07em] text-[#E1E0CC]/55">
                <th className="px-4 py-3">Crop</th>
                <th className="px-4 py-3 text-right">Test n</th>
                <th className="px-4 py-3 text-right">Accuracy</th>
                <th className="px-4 py-3 text-right">Macro P / R / F1</th>
                <th className="px-4 py-3 text-center">Threshold</th>
                <th className="px-4 py-3 text-right">Coverage / Sel. Acc</th>
                <th className="px-4 py-3 text-right">ONNX Latency</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((m) => (
                <tr key={m.crop} className="border-b border-[#262620]/70 last:border-none hover:bg-[#1A1A16]/70">
                  <td className="px-4 py-3 font-medium text-[#E1E0CC]">{m.display_name}</td>
                  <td className="px-4 py-3 text-right text-[#E1E0CC]/75">{m.test_count}</td>
                  <td className="px-4 py-3 text-right font-semibold text-[#84AD82]">
                    {(m.test_accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right text-[#E1E0CC]/75">
                    {(m.macro_precision * 100).toFixed(1)}% / {(m.macro_recall * 100).toFixed(1)}% /{" "}
                    {(m.macro_f1 * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-center">
                    <span className="rounded-full border border-[#35342C] bg-[#0B0B09] px-2.5 py-0.5 text-xs text-[#E1E0CC]">
                      {m.tuned_threshold.toFixed(2)}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right text-[#E1E0CC]/75">
                    {(m.test_selective_at_tuned.coverage * 100).toFixed(1)}% /{" "}
                    {(m.test_selective_at_tuned.selective_accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right text-[#E1E0CC]/85">
                    {m.latency.onnx_cpu_ms_median !== undefined
                      ? `${m.latency.onnx_cpu_ms_median.toFixed(2)} ms`
                      : "n/a"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-crop detailed cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {metrics.map((m) => (
          <div
            key={m.crop}
            className="flex flex-col overflow-hidden rounded-2xl border border-[#262620] bg-[#141411]"
          >
            <div className="flex items-center justify-between border-b border-[#262620] px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-[#E1E0CC]">{m.display_name}</h3>
                <p className="text-[11px] text-[#E1E0CC]/50">
                  {m.backbone} &middot; test n={m.test_count}
                </p>
              </div>
              <span className="rounded-full border border-[#35342C] bg-[#1A1A16] px-2.5 py-1 text-xs font-semibold text-[#84AD82] tabular-nums">
                {(m.test_accuracy * 100).toFixed(2)}%
              </span>
            </div>

            {m.note && (
              <div className="border-b border-[#262620] bg-[#D9A441]/10 px-5 py-2 text-[11px] text-[#EED091]">
                {m.note}
              </div>
            )}

            <div className="overflow-x-auto px-4 py-3">
              <table className="w-full text-left text-xs tabular-nums">
                <thead>
                  <tr className="border-b border-[#262620] text-[10px] uppercase tracking-[0.06em] text-[#E1E0CC]/50">
                    <th className="py-2 pr-2">Class</th>
                    <th className="py-2 px-2 text-right">P</th>
                    <th className="py-2 px-2 text-right">R</th>
                    <th className="py-2 px-2 text-right">F1</th>
                    <th className="py-2 px-2 text-right">n</th>
                    <th className="py-2 pl-2 text-center">&gt;=85%</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(m.per_class).map(([key, c]) => (
                    <tr key={key} className="border-b border-[#262620]/50 last:border-none">
                      <td className="py-2 pr-2 text-[#E1E0CC]/90">{c.display_label}</td>
                      <td className="py-2 px-2 text-right text-[#E1E0CC]/70">
                        {(c.precision * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-2 text-right text-[#E1E0CC]/70">
                        {(c.recall * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-2 text-right text-[#E1E0CC]/70">
                        {(c.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-2 text-right text-[#E1E0CC]/55">{c.support}</td>
                      <td className="py-2 pl-2 text-center">
                        {c.meets_85_recall_target ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#84AD82]/15 px-2 py-0.5 text-[10px] font-semibold text-[#84AD82]">
                            <CheckCircle2 className="h-3 w-3" /> PASS
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#D96B52]/15 px-2 py-0.5 text-[10px] font-semibold text-[#D96B52]">
                            <AlertTriangle className="h-3 w-3" /> BELOW
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {m.confusion_matrix_url && (
              <div className="border-t border-[#262620] bg-[#0B0B09] p-4">
                <img
                  src={m.confusion_matrix_url}
                  alt={`${m.display_name} confusion matrix`}
                  className="mx-auto max-h-80 w-auto rounded-lg object-contain"
                />
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
