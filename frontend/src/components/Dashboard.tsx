import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUp,
  ArrowUpRight,
  Clock,
  Leaf,
  RotateCcw,
  ShieldCheck,
  Upload,
} from "lucide-react";
import {
  FieldContextBar,
  MultimodalAssistantCard,
  MultimodalCheckCard,
} from "@/components/MultimodalPanel";
import { cn } from "@/lib/utils";
import type {
  CropInfo,
  MultimodalContextInput,
  MultimodalStatus,
  PredictionResult,
  ScanHistoryEntry,
} from "@/types";

const EMPTY_CONTEXT: MultimodalContextInput = {
  plant_part: "",
  weather: "",
  growth_stage: "",
  symptoms: [],
  symptom_text: "",
};

interface DashboardProps {
  onBackToHero: () => void;
}

function ConfidenceDonut({
  pct,
  color,
  subtitle,
}: {
  pct: number;
  color: string;
  subtitle: string;
}) {
  const r = 44;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = circ * (1 - clamped / 100);

  return (
    <div className="flex flex-col items-center gap-2 py-1">
      <svg width="132" height="132" viewBox="0 0 120 120">
        <circle cx="60" cy="60" r={r} fill="none" stroke="#262620" strokeWidth="10" />
        <circle
          cx="60"
          cy="60"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circ}
          strokeDashoffset={offset}
          transform="rotate(-90 60 60)"
          style={{ transition: "stroke-dashoffset 0.55s cubic-bezier(0.16,1,0.3,1)" }}
        />
        <text
          x="60"
          y="61"
          textAnchor="middle"
          fill="#E1E0CC"
          fontSize="22"
          fontWeight="700"
          dominantBaseline="middle"
          className="tabular-nums"
        >
          {clamped.toFixed(0)}%
        </text>
      </svg>
      <div className="text-xs text-[#E1E0CC]/60 tabular-nums">{subtitle}</div>
    </div>
  );
}

function ProbabilityBars({ probabilities }: { probabilities: Record<string, number> | null }) {
  if (!probabilities) {
    return (
      <div className="py-8 text-center text-xs text-[#E1E0CC]/40">
        Probability distribution appears after analysis.
      </div>
    );
  }
  const items = Object.entries(probabilities).slice(0, 4);
  const w = 290;
  const h = 132;
  const topPad = 20;
  const botPad = 32;
  const chartH = h - topPad - botPad;
  const colW = w / Math.max(items.length, 1);
  const barW = Math.min(38, colW * 0.56);

  return (
    <svg width="100%" viewBox={`0 0 ${w} ${h}`} xmlns="http://www.w3.org/2000/svg">
      {[0, 0.5, 1].map((frac) => {
        const y = topPad + chartH * (1 - frac);
        return (
          <line key={frac} x1="8" y1={y} x2={w - 8} y2={y} stroke="#262620" strokeWidth="1" />
        );
      })}
      {items.map(([label, prob], i) => {
        const pct = Math.max(0, Math.min(100, prob * 100));
        const bh = Math.max(3, chartH * (pct / 100));
        const cx = colW * i + colW / 2;
        const x = cx - barW / 2;
        const y = topPad + chartH - bh;
        const fill = i === 0 ? "#E1E0CC" : "#4A4A3E";
        const short = label.length <= 13 ? label : `${label.slice(0, 12).trimEnd()}.`;
        return (
          <g key={label}>
            <rect x={x} y={y} width={barW} height={bh} rx="4" fill={fill} />
            <text
              x={cx}
              y={y - 6}
              textAnchor="middle"
              fill="#E1E0CC"
              fontSize="10"
              fontWeight="600"
              className="tabular-nums"
            >
              {pct.toFixed(0)}%
            </text>
            <text x={cx} y={h - 10} textAnchor="middle" fill="#9A9988" fontSize="9">
              {short}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function Dashboard({ onBackToHero }: DashboardProps) {
  const [crops, setCrops] = useState<CropInfo[]>([]);
  const [disclaimer, setDisclaimer] = useState<string>("");
  const [selectedCropKey, setSelectedCropKey] = useState<string>("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [scanId, setScanId] = useState<string>("--");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<ScanHistoryEntry[]>([]);

  const [mmStatus, setMmStatus] = useState<MultimodalStatus | null>(null);
  const [fieldContext, setFieldContext] = useState<MultimodalContextInput>(EMPTY_CONTEXT);

  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch("/api/crops")
      .then((r) => {
        if (!r.ok) throw new Error("Unable to load crops from local API.");
        return r.json();
      })
      .then((data) => {
        setCrops(data.crops || []);
        setDisclaimer(data.disclaimer || "");
      })
      .catch(() => {
        setError("Cannot reach the local LEAF_IQ backend API at 127.0.0.1:8000.");
      });
    fetch("/api/multimodal/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setMmStatus(data as MultimodalStatus);
      })
      .catch(() => {
        // leave null; UI gracefully defaults to Offline Grounded KB
      });
  }, []);

  const selectedCrop = crops.find((c) => c.key === selectedCropKey) || null;
  const trainedCount = crops.filter((c) => c.status === "trained").length;

  const runAnalysis = useCallback(
    async (cropKey: string, file: File) => {
      setAnalyzing(true);
      setError(null);
      try {
        const fd = new FormData();
        fd.append("crop", cropKey);
        fd.append("file", file);
        fd.append("plant_part", fieldContext.plant_part);
        fd.append("weather", fieldContext.weather);
        fd.append("growth_stage", fieldContext.growth_stage);
        fd.append("symptoms", JSON.stringify(fieldContext.symptoms));
        fd.append("symptom_text", fieldContext.symptom_text);
        const resp = await fetch("/api/predict", { method: "POST", body: fd });
        const payload = await resp.json();
        if (!resp.ok) {
          throw new Error(payload.detail || "Prediction request failed.");
        }
        const pred = payload as PredictionResult;
        const nextId = `LIQ-${String(history.length + 1).padStart(4, "0")}`;
        setResult(pred);
        setScanId(nextId);
        setHistory((prev) => [
          ...prev,
          {
            scanId: nextId,
            time: pred.time_short,
            crop: pred.crop_display,
            label: pred.predicted_label,
            confidence: pred.confidence,
            uncertain: pred.is_uncertain,
            isHealthy: pred.is_healthy,
          },
        ]);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unable to analyze image.");
      } finally {
        setAnalyzing(false);
      }
    },
    [fieldContext, history.length]
  );

  const handleFileSelected = (file: File | undefined) => {
    if (!file || !selectedCropKey) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(url);
    setResult(null);
    void runAnalysis(selectedCropKey, file);
  };

  const handleCropChange = (key: string) => {
    setSelectedCropKey(key);
    setError(null);
    setResult(null);
    setScanId("--");
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setSelectedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleReset = () => {
    setSelectedCropKey("");
    setError(null);
    setResult(null);
    setScanId("--");
    setFieldContext(EMPTY_CONTEXT);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setSelectedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const tone = !result
    ? "idle"
    : result.is_uncertain
    ? "uncertain"
    : result.is_healthy
    ? "healthy"
    : "disease";

  const toneColor =
    tone === "healthy"
      ? "#84AD82"
      : tone === "disease"
      ? "#D96B52"
      : tone === "uncertain"
      ? "#D9A441"
      : "#3A3930";

  return (
    <section id="dashboard" className="min-h-screen w-full bg-[#080807] text-[#E1E0CC]">
      <div className="mx-auto max-w-[1340px] px-4 py-6 sm:px-6">
        {/* Top Bar (Matches PrismaHero void black + warm bone #E1E0CC aesthetic) */}
        <header className="relative mb-4 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#262620] bg-[#0F0F0D] px-5 py-3.5">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={onBackToHero}
              className="group flex items-center gap-2.5 border-r border-[#262620] pr-4 text-left"
              title="Back to Hero"
            >
              <span className="flex h-8 w-8 items-center justify-center rounded-full border border-[#35342C] bg-black transition-colors group-hover:border-[#E1E0CC]">
                <Leaf className="h-4 w-4 text-[#E1E0CC]" />
              </span>
              <div>
                <div className="text-sm font-semibold tracking-tight text-[#E1E0CC]">LEAF_IQ</div>
                <div className="text-[10px] uppercase tracking-[0.12em] text-[#E1E0CC]/45">
                  Diagnostics
                </div>
              </div>
            </button>
            <div>
              <div className="text-sm font-medium text-[#E1E0CC]">
                Dashboard &nbsp;|&nbsp; {selectedCrop ? selectedCrop.display_name : "Select Crop"}
              </div>
              <div className="text-[11px] text-[#E1E0CC]/45">
                Offline Coastal Crop Disease Support
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="rounded-full border border-[#35342C] bg-[#1A1A16] px-3 py-1 text-[11px] font-medium text-[#84AD82]">
              {mmStatus?.offline_ready === false ? "Hybrid Multimodal" : "Offline Multimodal"}
            </span>
            <span className="hidden rounded-full border border-[#262620] bg-[#141411] px-3 py-1 text-[11px] text-[#E1E0CC]/70 sm:inline-block tabular-nums">
              {trainedCount} Crops Active
            </span>
            <button
              type="button"
              onClick={onBackToHero}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#262620] bg-[#141411] px-3 py-1 text-[11px] text-[#E1E0CC]/75 transition-colors hover:border-[#E1E0CC]/50 hover:text-[#E1E0CC]"
            >
              <ArrowUp className="h-3 w-3" /> Top
            </button>
          </div>
        </header>

        <div className="space-y-4">
            {/* Crop Selector Strip */}
            <section className="rounded-2xl border border-[#262620] bg-[#141411] px-5 py-3.5">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#E1E0CC]/55">
                  Step 01 — Select Crop (Required Before Upload)
                </span>
                {selectedCrop && selectedCrop.confidence_threshold !== undefined && (
                  <span className="text-[11px] text-[#E1E0CC]/60 tabular-nums">
                    Abstention threshold: <strong className="text-[#E1E0CC]">{selectedCrop.confidence_threshold.toFixed(2)}</strong>
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {crops.map((c) => {
                  const isActive = c.key === selectedCropKey;
                  const disabled = c.status !== "trained";
                  return (
                    <button
                      key={c.key}
                      type="button"
                      disabled={disabled}
                      onClick={() => handleCropChange(c.key)}
                      className={cn(
                        "rounded-full border px-4 py-1.5 text-xs font-medium transition-all",
                        isActive
                          ? "border-[#E1E0CC] bg-[#E1E0CC] text-black"
                          : disabled
                          ? "cursor-not-allowed border-[#262620] bg-[#0E0E0C] text-[#E1E0CC]/30"
                          : "border-[#2F2E27] bg-[#0E0E0C] text-[#E1E0CC]/80 hover:border-[#E1E0CC]/60 hover:text-[#E1E0CC]"
                      )}
                    >
                      {c.display_name}
                      {c.status === "trained" && c.has_healthy === false ? " (Disease-Only)" : ""}
                      {disabled ? " (Pending)" : ""}
                    </button>
                  );
                })}
              </div>
              {selectedCrop && selectedCrop.note && (
                <div className="mt-2.5 rounded-lg border border-[#D9A441]/30 bg-[#D9A441]/10 px-3 py-1.5 text-[11px] text-[#EED091]">
                  Dataset note: {selectedCrop.note}
                </div>
              )}
              {error && (
                <div className="mt-2.5 rounded-lg border border-[#D96B52]/40 bg-[#D96B52]/10 px-3 py-2 text-xs text-[#F3B7A8]">
                  {error}
                </div>
              )}
            </section>

            {/* Step 02: Optional Multimodal Field Context & Symptoms */}
            <FieldContextBar
              status={mmStatus}
              context={fieldContext}
              onChange={setFieldContext}
              onClear={() => setFieldContext(EMPTY_CONTEXT)}
            />

            {/* Main 2-Column Diagnostic Grid */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              {/* Left/Center Main Scan Analysis Card */}
              <section className="rounded-2xl border border-[#262620] bg-[#141411] p-5 lg:col-span-8">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#262620] pb-3">
                  <div>
                    <h2 className="text-base font-semibold uppercase tracking-[0.06em] text-[#E1E0CC]">
                      Scan Analysis: {selectedCrop ? selectedCrop.display_name : "Select Crop"}
                    </h2>
                    <p className="mt-0.5 text-[11px] text-[#E1E0CC]/45 tabular-nums">
                      Scan ID: {scanId} &nbsp;|&nbsp;{" "}
                      {result ? `Timestamp: ${result.timestamp}` : "Awaiting image upload"}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={!selectedCropKey || !selectedFile || analyzing}
                      onClick={() => selectedFile && selectedCropKey && runAnalysis(selectedCropKey, selectedFile)}
                      className="group inline-flex items-center gap-2 rounded-full bg-[#E1E0CC] py-1 pl-4 pr-1 text-xs font-semibold text-black transition-all hover:bg-[#ecebd9] disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {analyzing ? "Analyzing..." : "Re-Analyze"}
                      <span className="flex h-6 w-6 items-center justify-center rounded-full bg-black">
                        <ArrowUpRight className="h-3.5 w-3.5 text-[#E1E0CC]" />
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={handleReset}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#2F2E27] bg-[#0E0E0C] px-3 py-1.5 text-xs font-medium text-[#E1E0CC]/75 hover:border-[#E1E0CC]/50 hover:text-[#E1E0CC]"
                    >
                      <RotateCcw className="h-3 w-3" /> Reset
                    </button>
                  </div>
                </div>

                {/* Dual Side-by-Side Image Panels */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {/* Input Scan */}
                  <div className="flex flex-col">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-[#E1E0CC]/65">
                      <span>Input Scan</span>
                      {selectedCropKey && (
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="text-[#E1E0CC]/80 underline-offset-2 hover:underline"
                        >
                          {previewUrl ? "Replace" : "Choose file"}
                        </button>
                      )}
                    </div>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      disabled={!selectedCropKey}
                      onChange={(e) => handleFileSelected(e.target.files?.[0])}
                      className="hidden"
                    />
                    <div
                      onClick={() => selectedCropKey && fileInputRef.current?.click()}
                      onDragOver={(e) => {
                        if (selectedCropKey) e.preventDefault();
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        if (selectedCropKey) handleFileSelected(e.dataTransfer.files?.[0]);
                      }}
                      className={cn(
                        "relative flex h-72 items-center justify-center overflow-hidden rounded-xl border bg-[#0B0B09] transition-colors",
                        selectedCropKey
                          ? "cursor-pointer border-[#35342C] hover:border-[#E1E0CC]/60"
                          : "cursor-not-allowed border-[#262620] opacity-60"
                      )}
                    >
                      {previewUrl ? (
                        <img src={previewUrl} alt="Uploaded crop leaf" className="h-full w-full object-cover" />
                      ) : (
                        <div className="px-6 text-center">
                          <Upload className="mx-auto mb-2.5 h-7 w-7 text-[#E1E0CC]/45" />
                          <div className="text-xs font-medium text-[#E1E0CC]/75">
                            {selectedCropKey
                              ? "Click or drop a clear leaf photo"
                              : "Select a crop in Step 01 first"}
                          </div>
                          <div className="mt-1 text-[11px] text-[#E1E0CC]/40">
                            JPG, PNG, or WebP &middot; processed offline
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Grad-CAM Model Attention */}
                  <div className="flex flex-col">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-[#E1E0CC]/65">
                      <span>Model Attention (Grad-CAM)</span>
                      <span className="text-[10px] text-[#E1E0CC]/40">Not segmentation</span>
                    </div>
                    <div className="relative flex h-72 items-center justify-center overflow-hidden rounded-xl border border-[#262620] bg-[#0B0B09]">
                      {analyzing ? (
                        <div className="text-xs text-[#E1E0CC]/60">Computing inference and attention map...</div>
                      ) : result?.gradcam_url ? (
                        <img
                          src={result.gradcam_url}
                          alt="Grad-CAM model attention overlay"
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="px-6 text-center">
                          <Activity className="mx-auto mb-2.5 h-7 w-7 text-[#E1E0CC]/30" />
                          <div className="text-xs text-[#E1E0CC]/45">
                            Attention overlay appears after analysis
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Detected Disease Headline & Summary */}
                <div className="mt-4 rounded-xl border border-[#262620] bg-[#0E0E0C] px-4 py-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#E1E0CC]/45">
                    Detected Result
                  </div>
                  <div className="mt-1 flex flex-wrap items-baseline gap-2.5">
                    <h3 className="text-xl font-semibold tracking-tight text-[#E1E0CC]">
                      {result ? result.predicted_label : "Awaiting Scan"}
                    </h3>
                    {result && (
                      <span
                        className="text-sm font-medium tabular-nums"
                        style={{ color: toneColor }}
                      >
                        ({(result.confidence * 100).toFixed(1)}% Confidence)
                      </span>
                    )}
                    <span
                      className="rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.06em]"
                      style={{
                        color: result ? toneColor : "#9A9988",
                        backgroundColor:
                          tone === "healthy"
                            ? "rgba(132,173,130,0.14)"
                            : tone === "disease"
                            ? "rgba(217,107,82,0.14)"
                            : tone === "uncertain"
                            ? "rgba(217,164,65,0.14)"
                            : "rgba(225,224,204,0.08)",
                      }}
                    >
                      {!result
                        ? "Idle"
                        : result.is_uncertain
                        ? "Consult Expert"
                        : result.is_healthy
                        ? "Healthy"
                        : "Condition Detected"}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#E1E0CC]/65">
                    {result
                      ? `Cause: ${result.pathogen}. Threshold check: ${(result.confidence * 100).toFixed(
                          1
                        )}% vs. ${(result.threshold * 100).toFixed(
                          0
                        )}% tuned threshold. Grad-CAM highlights regions influencing the classifier score.`
                      : "Upload a leaf or plant photograph to run offline ONNX classification and visualize model attention."}
                  </p>
                  <MultimodalCheckCard assessment={result?.multimodal} />
                </div>
              </section>

              {/* Right Telemetry Rail (3 Stacked Cards) */}
              <aside className="flex flex-col gap-4 lg:col-span-4">
                <div className="rounded-2xl border border-[#262620] bg-[#141411] p-4">
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
                      Model Confidence
                    </h3>
                    <span className="text-[11px] text-[#E1E0CC]/45">vs. Threshold</span>
                  </div>
                  <ConfidenceDonut
                    pct={result ? result.confidence * 100 : 0}
                    color={toneColor}
                    subtitle={
                      result
                        ? `Threshold: ${(result.threshold * 100).toFixed(0)}%  |  ${
                            result.is_uncertain ? "Abstain" : "Accepted"
                          }`
                        : "Threshold: --"
                    }
                  />
                </div>

                <div className="rounded-2xl border border-[#262620] bg-[#141411] p-4">
                  <div className="mb-3 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
                      Inference Telemetry
                    </h3>
                    <span className="inline-flex items-center gap-1 text-[11px] text-[#E1E0CC]/45">
                      <Clock className="h-3 w-3" /> CPU
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5 tabular-nums">
                    <div className="rounded-xl border border-[#262620] bg-[#0E0E0C] px-3 py-2">
                      <div className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/45">
                        Test Acc
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-[#84AD82]">
                        {result?.model_metadata.test_accuracy != null
                          ? `${(result.model_metadata.test_accuracy * 100).toFixed(1)}%`
                          : selectedCrop?.test_accuracy != null
                          ? `${(selectedCrop.test_accuracy * 100).toFixed(1)}%`
                          : "--"}
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#262620] bg-[#0E0E0C] px-3 py-2">
                      <div className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/45">
                        Latency
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-[#E1E0CC]">
                        {result
                          ? `${result.latency_ms.toFixed(1)} ms`
                          : selectedCrop?.latency_ms != null
                          ? `${selectedCrop.latency_ms.toFixed(1)} ms`
                          : "--"}
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#262620] bg-[#0E0E0C] px-3 py-2">
                      <div className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/45">
                        Classes
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-[#E1E0CC]">
                        {result?.model_metadata.num_classes ?? selectedCrop?.num_classes ?? "--"}
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#262620] bg-[#0E0E0C] px-3 py-2">
                      <div className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/45">
                        Engine
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-[#E1E0CC]">
                        {result ? result.backend.toUpperCase() : "ONNX"}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="rounded-2xl border border-[#262620] bg-[#141411] p-4">
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
                      Class Distribution
                    </h3>
                    <span className="text-[11px] text-[#E1E0CC]/45">Softmax Top-4</span>
                  </div>
                  <ProbabilityBars probabilities={result?.probabilities ?? null} />
                </div>
              </aside>
            </div>

            {/* Bottom Two-Column Row: Prevention + Session Scan Log */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <section className="rounded-2xl border border-[#262620] bg-[#141411] p-5 lg:col-span-5">
                <div className="mb-2 flex items-center justify-between">
                  <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/55">
                    <ShieldCheck className="h-3.5 w-3.5 text-[#84AD82]" />
                    Recommended Prevention
                  </div>
                  <span className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/40">
                    Static JSON
                  </span>
                </div>
                {result ? (
                  <>
                    <h3 className="text-base font-semibold text-[#E1E0CC]">
                      {result.advisory_title}
                    </h3>
                    <ol className="mt-3 list-decimal space-y-2 pl-5 text-xs leading-relaxed text-[#E1E0CC]/80">
                      {result.prevention_steps.map((step, i) => (
                        <li key={i}>{step}</li>
                      ))}
                    </ol>
                    <div className="mt-4 rounded-xl border border-[#262620] bg-[#0E0E0C] px-3.5 py-2.5 text-[11px] leading-relaxed text-[#E1E0CC]/60">
                      <div className="mb-1 font-semibold text-[#E1E0CC]/85">
                        Verified Sources (not generated text)
                      </div>
                      {result.sources.map((src, i) => (
                        <div key={i}>- {src}</div>
                      ))}
                    </div>
                  </>
                ) : (
                  <p className="mt-2 text-xs leading-relaxed text-[#E1E0CC]/55">
                    After running a scan, verified prevention and management steps from ICAR
                    institutes and state agricultural universities will appear here.
                  </p>
                )}
              </section>

              <section className="rounded-2xl border border-[#262620] bg-[#141411] p-5 lg:col-span-7">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
                    Session Scan Log
                  </h3>
                  <span className="text-[11px] text-[#E1E0CC]/45 tabular-nums">
                    {history.length} Scan{history.length === 1 ? "" : "s"}
                  </span>
                </div>
                {history.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-[#2F2E27] py-10 text-center text-xs text-[#E1E0CC]/45">
                    No scans recorded in this session yet. Analyze an image to populate the log.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs tabular-nums">
                      <thead>
                        <tr className="border-b border-[#262620] text-[10px] uppercase tracking-[0.07em] text-[#E1E0CC]/45">
                          <th className="py-2 pr-2">Time</th>
                          <th className="py-2 px-2">Scan ID</th>
                          <th className="py-2 px-2">Crop</th>
                          <th className="py-2 px-2">Prediction</th>
                          <th className="py-2 px-2 text-right">Conf</th>
                          <th className="py-2 pl-2">Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...history].reverse().slice(0, 8).map((entry) => {
                          const c = entry.uncertain
                            ? "#D9A441"
                            : entry.isHealthy
                            ? "#84AD82"
                            : "#D96B52";
                          const pct = entry.confidence * 100;
                          return (
                            <tr
                              key={entry.scanId}
                              className="border-b border-[#262620]/60 last:border-none"
                            >
                              <td className="py-2.5 pr-2 text-[#E1E0CC]/65">{entry.time}</td>
                              <td className="py-2.5 px-2">
                                <span
                                  className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
                                  style={{
                                    color: c,
                                    backgroundColor: entry.uncertain
                                      ? "rgba(217,164,65,0.14)"
                                      : entry.isHealthy
                                      ? "rgba(132,173,130,0.14)"
                                      : "rgba(217,107,82,0.14)",
                                  }}
                                >
                                  {entry.scanId}
                                </span>
                              </td>
                              <td className="py-2.5 px-2 text-[#E1E0CC]/80">{entry.crop}</td>
                              <td className="py-2.5 px-2 text-[#E1E0CC]">{entry.label}</td>
                              <td className="py-2.5 px-2 text-right text-[#E1E0CC]/85">
                                {pct.toFixed(1)}%
                              </td>
                              <td className="py-2.5 pl-2">
                                <svg width="60" height="10" viewBox="0 0 60 10">
                                  <rect x="0" y="2" width="60" height="6" rx="3" fill="#262620" />
                                  <rect
                                    x="0"
                                    y="2"
                                    width={Math.max(3, pct * 0.6)}
                                    height="6"
                                    rx="3"
                                    fill={c}
                                  />
                                </svg>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </div>

            {/* Grounded Multimodal Assistant */}
            <MultimodalAssistantCard
              status={mmStatus}
              cropKey={selectedCropKey}
              selectedFile={selectedFile}
              result={result}
              fieldContext={fieldContext}
            />
        </div>

        {/* Footer Disclaimer */}
        <footer className="mt-4 rounded-xl border border-[#262620] bg-[#0F0F0D] px-4 py-3 text-[11px] leading-relaxed text-[#E1E0CC]/50">
          <strong className="text-[#E1E0CC]/75">Disclaimer:</strong>{" "}
          {disclaimer ||
            "This app is a support tool and does not replace an agriculture officer."}{" "}
          Confidence thresholding cannot catch every unrelated photograph. Grad-CAM highlights
          regions influencing the classifier score and is not lesion segmentation or severity
          scoring.
        </footer>
      </div>
    </section>
  );
}
