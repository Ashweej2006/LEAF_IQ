import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { Dashboard } from "@/components/Dashboard";
import { MetricsView } from "@/components/MetricsView";
import { PrismaHero } from "@/components/ui/prisma-hero";
import type { CropMetrics } from "@/types";

export function App() {
  const [cropCount, setCropCount] = useState<number>(6);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [metrics, setMetrics] = useState<CropMetrics[]>([]);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && typeof data.trained_crops === "number") {
          setCropCount(data.trained_crops);
        }
      })
      .catch(() => {
        // Offline / API not yet reachable — keep default cleanly
      });
  }, []);

  useEffect(() => {
    if (!metricsOpen || metrics.length > 0 || metricsLoading) return;
    setMetricsLoading(true);
    setMetricsError(null);
    fetch("/api/metrics")
      .then((r) => {
        if (!r.ok) throw new Error("Failed to load evaluation metrics.");
        return r.json();
      })
      .then((data) => setMetrics(data.metrics || []))
      .catch((err) => setMetricsError(err instanceof Error ? err.message : "Metrics unavailable."))
      .finally(() => setMetricsLoading(false));
  }, [metricsOpen, metrics.length, metricsLoading]);

  useEffect(() => {
    if (!metricsOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMetricsOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [metricsOpen]);

  const scrollToDashboard = () => {
    document.getElementById("dashboard")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const scrollToHero = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="min-h-screen bg-[#080807] text-[#E1E0CC]">
      {/* Animated Hero -> scrolls directly into Dashboard */}
      <PrismaHero
        title="LEAF_IQ"
        description="Offline coastal crop disease detection powered by MobileNetV3-Large ONNX classifiers, Grad-CAM attention visualization, and verified ICAR and state agricultural university prevention steps."
        primaryLabel="Dashboard"
        onPrimaryClick={scrollToDashboard}
        secondaryLabel="Metrics"
        onSecondaryClick={() => setMetricsOpen(true)}
        metaLabel={`Offline ONNX  /  ${cropCount} Crops Ready`}
      />

      {/* Multimodal Diagnostic Dashboard directly below Hero */}
      <Dashboard onBackToHero={scrollToHero} />

      {/* Lightweight Metrics Modal (no separate metrics page) */}
      <AnimatePresence>
        {metricsOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={() => setMetricsOpen(false)}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 backdrop-blur-sm sm:p-6"
          >
            <motion.div
              initial={{ opacity: 0, y: 18, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 12, scale: 0.98 }}
              transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
              onClick={(e) => e.stopPropagation()}
              className="flex max-h-[90vh] w-full max-w-[1200px] flex-col overflow-hidden rounded-2xl border border-[#2F2E27] bg-[#0B0B09]"
            >
              <div className="flex items-center justify-between border-b border-[#262620] bg-[#0F0F0D] px-5 py-3.5">
                <div>
                  <h2 className="text-sm font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]">
                    Model Metrics &amp; Confusion Matrices
                  </h2>
                  <p className="text-[11px] text-[#E1E0CC]/50">
                    Held-out test results across all trained crops
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setMetricsOpen(false)}
                  aria-label="Close metrics modal"
                  className="flex h-8 w-8 items-center justify-center rounded-full border border-[#35342C] bg-black text-[#E1E0CC]/80 transition-colors hover:border-[#E1E0CC] hover:text-[#E1E0CC]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="overflow-y-auto p-5">
                <MetricsView
                  metrics={metrics}
                  loading={metricsLoading}
                  error={metricsError}
                />
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;
